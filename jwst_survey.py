"""LightCurveLynx survey tables for JWST/NIRCam imaging programs, executed or planned.

Every survey is described by one *exposure table*: one row per detector exposure, with
the columns listed in ``utils.EXPOSURE_COLUMNS``. Three builders produce it:

* ``exposures_from_apt``   planned programs: an APT ``.aptx`` file (geometry from pysiaf)
* ``exposures_from_mast``  executed programs: MAST JWST keyword search (no downloads)
* ``exposures_from_cal``   executed programs: stage-2 ``*_cal.fits`` headers (+ sky level)

Calibration quantities a plan cannot contain (PHOTMJSR, gain, sky background) are filled
from a *reference lookup* keyed by (filter, detector), built from executed data with
``reference_lookup``. ``NIRCamObsTable`` turns the exposure table into the inputs of
LightCurveLynx's ``PoissonFluxNoiseModel``; ``build_nircam_surveys`` returns one
``SurveyInfo`` per channel (SW, LW), each with its own single-detector footprint.

Noise inputs derived per row (units in brackets):

* ``exptime``    = NINTS * (NGROUPS - 1) * TGROUP                          [s]
* ``read_noise`` = sqrt(12 (n-1) / (m n (n+1))) * sigma_CDS / sqrt(2)      [e-/pixel/ramp]
                   with n = NGROUPS and m = NFRAMES. MULTIACCUM read-noise term of Rauscher
                   et al. (2007, PASP 119, 768, Eq. 1), general to JWST H2RG detectors and
                   adopted by the JWST ETC (Pontoppidan et al. 2016); NIRCam sigma_CDS from
                   JDox. sigma_read = sigma_CDS / sqrt(2) is the noise of a single read,
                   sigma_CDS that of the difference of two reads, and read_noise that of a
                   fitted ramp (all per pixel, in electrons). White noise only (no 1/f).
* ``nexposure``  = NINTS, the number of ramps (integrations) in one cal file, i.e. in one
                   row; not the number of cal files. LightCurveLynx adds the read-noise
                   variance once per "exposure" (nexposure * read_noise^2 per pixel); the
                   name comes from Rubin, where a visit (one row) consists of two exposures.
                   For JWST, each integration is a separately fitted ramp with its own reads,
                   so it contributes independent read noise.
* ``zp``         = PHOTMJSR * PIXAR_SR * 1e15 / (gain * exptime)           [nJy/e-]
                   Flux in nJy per detected electron over the whole exposure (not per sec). 
                   This is how LightCurveLynx converts a model flux into electrons.
* ``sky_bg_e``   = sky [MJy/sr] / PHOTMJSR * gain * exptime                [e-/pixel]
                   Sky electrons per pixel over the exposure
* ``psf_footprint`` = PSF noise-equivalent area from STPSF (config/nircam_psf_nea.yaml),
                      or 2.266 (FWHM / pixel scale)^2 as a fallback          [pixels]
                      This is the number of pixels whose noise enters the flux measurement
                      (the NEA), from STPSF if available; otherwise from a Gaussian approximation

Instrument constants (gain, read noise, dark current, PSF FWHM, readout patterns, ...)
are read from ``config/nircam.yaml``; repository paths and small helpers are in ``utils.py``.
"""

from __future__ import annotations

import fnmatch
import re
import warnings
import xml.etree.ElementTree as ET
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clipped_stats

# Repository paths, NIRCam constants (from config/nircam.yaml), and helpers live in utils.py.
# They are imported here so that they are also available as jwst_survey.<name>.
from utils import (
    APT_DIR, CAL_DIR, CONFIG_DIR, DATA_DIR, OUTPUT_DIR, REPO_ROOT, cal_file_paths, output_path,
    EXPOSURE_COLUMNS, GAUSSIAN_NEA_FACTOR, NIRCAM, NIRCAM_ACTIVE_PIXELS, NIRCAM_CHANNEL_DEFAULTS,
    NIRCAM_PSF_NEA_PIX, load_psf_nea, noise_equivalent_area,
    NIRCAM_LW_DETECTORS, NIRCAM_PSF_FWHM_ARCSEC, NIRCAM_READOUT_PATTERNS,
    NIRCAM_REFERENCE_APERTURES, NIRCAM_SW_DETECTORS, NIRCAM_TFRAME_FULL,
    nircam_channel, nircam_filter, normalize_detector,
    parse_s_region, polygon_center_rotation, unit_mean,
)

__all__ = [
    # re-exported from utils.py
    "APT_DIR", "CAL_DIR", "CONFIG_DIR", "DATA_DIR", "OUTPUT_DIR", "REPO_ROOT", "cal_file_paths", "output_path",
    "EXPOSURE_COLUMNS", "GAUSSIAN_NEA_FACTOR", "NIRCAM", "NIRCAM_ACTIVE_PIXELS", "NIRCAM_CHANNEL_DEFAULTS",
    "NIRCAM_PSF_NEA_PIX", "load_psf_nea", "noise_equivalent_area",
    "NIRCAM_LW_DETECTORS", "NIRCAM_PSF_FWHM_ARCSEC", "NIRCAM_READOUT_PATTERNS", "NIRCAM_REFERENCE_APERTURES",
    "NIRCAM_SW_DETECTORS", "NIRCAM_TFRAME_FULL", "nircam_channel", "nircam_filter", "normalize_detector",
    "parse_s_region", "polygon_center_rotation", "unit_mean",
    # defined here
    "nircam_detector_polygons", "siaf_pixel_area_sr",
    "read_apt", "read_pointing_file", "exposures_from_apt", "exposures_from_mast", "read_cal_header", "exposures_from_cal",
    "observed_start_and_v3pa", "reference_lookup", "apply_reference", "ramp_read_noise",
    "nircam_footprint", "build_nircam_surveys", "five_sigma_depth", "compare_exposure_tables", "stack_epochs",
]

# ======================================================================================
# Detector footprints (pysiaf)
# ======================================================================================


@lru_cache(maxsize=1)
def _nircam_siaf():
    """The NIRCam SIAF (pysiaf), loaded once per session."""
    import pysiaf
    return pysiaf.Siaf("NIRCam")


def nircam_detector_polygons(ra, dec, v3pa, *, reference_aperture="NRCALL_FULL", detectors=None, v2v3=None):
    """Sky corners of each NIRCam detector for a pointing, using pysiaf.
    Answers: if the telescope points a given way, where on the sky does the
    ten NIRCam detectors fall? This is the geometric core of the APT builder.
    A plan says where to point and at what roll; this function turns that into
    detector corners on the sky. 

    Parameters
    ----------
    ra, dec : float
        Position (deg) placed at the reference point of ``reference_aperture``.
    v3pa : float
        Position angle of the telescope V3 axis at the reference point (deg).
    detectors : list of str, optional
        Detector names (e.g. ["NRCA1", ..., "NRCB5"]). Default: all ten.
    v2v3 : (float, float), optional
        Telescope-frame position (V2, V3; arcsec) at which (ra, dec) is placed, as given for
        each exposure in an APT pointing file. Default: the reference point of
        ``reference_aperture``. ``v3pa`` is then the V3 position angle at that position.

    Returns
    -------
    dict
        detector -> (ra_corners, dec_corners)
            Each dictionary entry represents the detector as a polygon on the sky
    """
    from pysiaf.utils import rotations

    # Load NIRCam's aperture definitions (cached: loading the SIAF takes ~0.1 s per call)
    siaf = _nircam_siaf()
    # Look up the requested reference aperture in the NIRCam SIAF
    ref = siaf[reference_aperture]
    # Construct the pointing attitude matrix. It tells pysiaf how to
    # map telescope-local coordinates into sky coordinates
    # By default (ra, dec) is placed at the reference point of the aperture; with v2v3, at that
    # telescope-frame position instead (an offset pointing, e.g. a mosaic tile from a pointing file)
    v2, v3 = (ref.V2Ref, ref.V3Ref) if v2v3 is None else v2v3
    att = rotations.attitude(v2, v3, ra, dec, v3pa)
    # Produce list of all 10 NIRCam detectors if detectors is not specified
    if detectors is None:
        detectors = sum(NIRCAM_SW_DETECTORS.values(), []) + sum(NIRCAM_LW_DETECTORS.values(), [])
    out = {}
    for det in detectors:
        # Look up the detector's full-aperture definition in the SIAF
        aper = siaf[f"{det}_FULL"]
        # Associate the aperture with the pointing attitude created earlier
        aper.set_attitude_matrix(att)
        # Obtain the detector's corner coordinates in the idl (ideal) coordinate system
        x, y = aper.corners("idl")
        # Transform the four IDL corners to sky coordinates
        out[det] = aper.idl_to_sky(x, y)
    return out


# Cache one result per detector: the SIAF is otherwise reloaded for every exposure row
# The cache lives in memory only, so it is emptied when the Python session ends
# After updating pysiaf mid-session, you must restart the kernel or call siaf_pixel_area_sr.cache_clear()
@lru_cache(maxsize=None)
def siaf_pixel_area_sr(detector):
    """Nominal pixel solid angle [sr] of a NIRCam detector from the SIAF plate scales.
       Supplies pixar_sr for planned exposures. a plan has no cal-file header from which
       to read PIXAR_SR, but the zeropoint needs it.
    """
    import pysiaf

    # Load the SIAF and select the detector's full-frame aperture
    # normalize_detector converts header names to SIAF names (NRCALONG --> NRCA5)
    aper = pysiaf.Siaf("NIRCam")[f"{normalize_detector(detector)}_FULL"]
    # XSciScale and YSciScale are the plate scales along the detector's x and y
    # pixel axes, in arcsec per pixel, at the aperture's reference point. Their
    # product is the pixel area in arcsec^2. This is converted to steradians
    return (aper.XSciScale * aper.YSciScale) * (np.pi / 180.0 / 3600.0) ** 2


# ======================================================================================
# Builder 1: APT file (planned programs)
# ======================================================================================


def _strip(tag):
    """Return an XML tag without its namespace.

    ElementTree stores a prefixed tag such as ``nci:Module`` as ``{namespace-URI}Module``;
    this returns ``Module``. Tags without a namespace are returned unchanged. Comparing
    stripped tags avoids hard-coding APT namespace URIs, which can change between versions.
    """
    return tag.split("}")[-1]


def _child_text(elem, name, default=None):
    """Return the stripped text of the first direct child of ``elem`` named ``name``.

    Namespaces are ignored (see ``_strip``), and only direct children are searched, not
    deeper descendants. Returns ``""`` for an empty element and ``default`` if no child
    matches, so a missing element can be told apart from an empty one. Values are
    returned as strings; the caller converts them.
    """
    for c in elem:
        if _strip(c.tag) == name:
            return (c.text or "").strip()
    return default


def _ms_to_mjd(ms):
    """Convert an APT Visit Planner time (milliseconds since 1970-01-01 UTC) to MJD.

    ``ms`` may be a string, as read from the XML. The time zone is set explicitly to UTC,
    so the result does not depend on the local time zone of the computer.
    """
    # MJD 40587 is 1970-01-01; Unix time has no leap seconds, so this equals the UTC MJD that
    # astropy gives for the same instant (Time(datetime(..., tzinfo=utc)).mjd), ~1000x faster.
    return 40587.0 + int(ms) / 86400000.0


def _parse_pcf(pcf):
    """Parse an APT 'StSchedulingPCF' string into (mjd, value, range-or-None) tuples.
       PCF stands for piecewise constant function: a quantity that holds one value 
       until a given time, then switches to another. The Visit Planner encodes it as
       a flat sequence of space-separated tokens: time value time value ... time
       Each value holds from the time before it until the next time, and the final
       time closes the last interval. Times are in milliseconds since 1970 (UTC).
       There are two kinds of PCF in the file:
        -Scheduling windows: the value is 1.0 when the observation can be scheduled
         and 0.0 when it cannot
        -Allowed roll angles (off-normal): a value may be followed by an extra token
         listing the allowed V3PA range in degrees, for example 0.0:0.81:346.83:359.99

        Example conceptual output: [
                                    (60600.125, 1.0, [(45.0,90.0), (270.0,315.0)]),
                                    (60601.125, 0.0, None)
                                    ]
    """
    # Split the PCF string on whitespace (put into list of strings, "toks")
    toks = pcf.split()
    # rows collects parsed results; i is the current index in toks
    rows, i = [], 0
    # Loop as long as at least two tokens remain, enough for a timestamp
    # and value pair
    while i + 1 < len(toks):
        # Assign the timestamp token (t) and the value token (v)
        t, v = toks[i], toks[i + 1]
        # Move the index past the timestamp and value
        i += 2
        # Initialize the optional range to None. Most PCF entries do not
        # have an angle range; those entries keep this value
        rng = None
        # Check whether another token exists and whether it contains a colon
        # A colon indicates an allowed-angle range such as 90:180 or multiple
        # intervals (for example, 45:90:270:315)
        if i < len(toks) and ":" in toks[i]:
            # Split the range token around colons and convert every value to
            # a Python float
            vals = [float(x) for x in toks[i].split(":")]
            # Pair each lower bound with the following upper bound
            # Ex: 45:90:270:315 --> [(45,90),(270,315)]
            # These are the allowed intervals in degrees
            rng = list(zip(vals[0::2], vals[1::2]))  # one or more (lo, hi) intervals in degrees
            i += 1
        # Add one parsed tuple to rows, with time converted to mjd
        rows.append((_ms_to_mjd(t), float(v), rng))
    # Final timestamp, marking end of planning period
    if i < len(toks):
        rows.append((_ms_to_mjd(toks[i]), np.nan, None))
    # Return the complete list of (mjd, value, range) tuples
    return rows


def _range_midpoint(intervals):
    """Midpoint (deg) of an allowed angle range given as one or more (lo, hi) intervals.

    APT writes a range that wraps through 0/360 deg as two intervals, e.g.
    [(0.0, 0.81), (346.83, 359.9999)]; these are merged before taking the midpoint.
    """
    # Sort the intervals by their tuple values
    iv = sorted(intervals)
    # Test for the special wrapping case
    if len(iv) == 2 and iv[0][0] <= 1e-3 and iv[1][1] >= 360.0 - 1e-3:
        # Create an unwrapped representation of the circular interval
        lo, hi = iv[1][0], iv[0][1] + 360.0
    else:
        # Ordinary interval(s) case
        lo, hi = iv[0][0], iv[-1][1]
        # Check whether there is more than one interval. If so, the 
        # function is dealing with disjoint ranges unless those
        # intervals were handled by the wrapping branch
        # E.g., [(45,90),(270,315)] --> lo=45,hi=315, midpoint=180 (not allowed)
        # FIX THIS: if this case happens, use midpoint of widest range and 
        # give message describing that this happened
        if len(iv) > 1:
            warnings.warn(f"Disjoint V3PA intervals {iv}; using the span of all of them.")
    # Calculate and normalize the midpoint
    return (0.5 * (lo + hi)) % 360.0


def _visit_planner(obs_elem, proposal_id):
    """Scheduling windows and field-of-regard V3PA ranges from the APT Visit Planner data.
    
    Parameters
    ----------
    obs_elem: XML element representing one APT observation
    proposal_id: str; e.g., "8060"

    Returns
    -------
    windows: list; time intervals in which the observation can be scheduled
             ex: [start MJD, end MJD]
    v3pa_ranges: list; for each date, the band of rolls allowed by the Sun, as
                 (MJD,intervals)
    """
    # Initialize text to None. This is used to remember whether matching
    # Visit Planner XML text was found inside obs_elem
    text = None
    # Iterate over obs_elem and every XML element nested beneath it
    for e in obs_elem.iter():
        # Search for an element containing the desired Visit Planner data
        # e.attrib.get("Name","") returns the Name attribute or "" if the 
        # attribute is missing (e.g., if there is no "Visit Planner:8060")
        # Missing attribute yields "false" and text remains None
        if _strip(e.tag) == "ToolValue" and f"Visit Planner:{proposal_id}:" in e.attrib.get("Name", ""):
            # When a matching ToolValue element is found, its text content
            # is assigned to text
            text = e.text
    # If no matching Visit Planner element is found, return two empty lists
    # Later yields an error because you need scheduling window + v3pa range
    if text is None:
        return [], []
    # Search the embedded text for an UpToDate attribute for the scheduling window
    # (\w+) captures one or more word characters - normally true or false - as a 
    # capture group. If no matching attribute exists, flag is None
    flag = re.search(r'<StVisitSchedulingWindows UpToDate="(\w+)"', text)
    # Check whether the freshness flag was found and has the value false
    if flag and flag.group(1).lower() == "false":
        # Get the observation number from the observation XML element
        number = _child_text(obs_elem, "Number")
        warnings.warn(f"APT obs {number}: Visit Planner data are flagged out of date; re-run the "
                      "Visit Planner in APT and save the file to refresh the scheduling windows.")
    # Search for the StSchedulingPCF attribute containing the scheduling-window data
    # If no match exists, m is None
    m = re.search(r'<StVisitSchedulingWindows[^>]*StSchedulingPCF="([^"]+)"', text)
    # Initialize the output list of scheduling windows
    # Each entry will have the form (start_mjd, end_mjd)
    windows = []
    # Only attempt to parse scheduling data if the PCF attribute was found
    if m:
        # Pass the scheduling PCF string (m.group(1)) to _parse_pcf()
        # The result is a list of tuples: (mjd, value, range-or-None)
        rows = _parse_pcf(m.group(1))
        # The third term is ignored for scheduling windows because it contains
        # angle-range data rather than binary schedule availability
        # Convert consecutive state points into intervals. This pairs each PCF
        # row with the next one, so that each pair is one segment from t0 to t1
        # with value v (1.0 = schedulable). The final row only supplies the end of 
        # the last segment.
        for (t0, v, _), (t1, _, _) in zip(rows[:-1], rows[1:]):
            # Test whether the schedule is active during the interval beginning at t0
            if v == 1.0:
                # Append the active interval to windows; appends (start_mjd, end_mjd)
                windows.append((t0, t1))
    # Search for off-normal V3PA data
    m = re.search(r'Type="off-normal" StSchedulingPCF="([^"]+)"', text)
    # Build the V3PA-range list in one conditional list comprehension
    # Only parses the PCF if m exists (i.e., if a match was found)
    # Only keeps entries that contain a range
    v3pa_ranges = [(t, rng) for t, v, rng in _parse_pcf(m.group(1)) if rng] if m else []
    # Return the scheduling availability and time-specific angle constraints
    return windows, v3pa_ranges


def _subpixel_positions(tmpl):
    """Number of subpixel dither positions of a NIRCam imaging template: SubpixelPositions if
    given, otherwise the number in a named pattern (e.g. "3-POINT-SMALL-WITH-NIRISS"), else 1."""
    n = _child_text(tmpl, "SubpixelPositions")
    if n:
        return int(n)
    m = re.match(r"(\d+)-POINT", _child_text(tmpl, "SubpixelDitherType") or "")
    return int(m.group(1)) if m else 1


def _visit_planner_visits(obs_elem, proposal_id):
    """Visit Planner data of every visit of an observation (mosaic tiles are separate visits).

    Returns {visit number: {"windows": [...], "v3pa_ranges": [...], "up_to_date": bool}},
    with windows and ranges as in ``_visit_planner``.
    """
    out = {}
    for e in obs_elem.iter():
        name = e.attrib.get("Name", "")
        if _strip(e.tag) != "ToolValue" or not name.startswith(f"Visit Planner:{proposal_id}:"):
            continue
        text = e.text or ""
        m = re.search(r'<StVisitSchedulingWindows[^>]*StSchedulingPCF="([^"]+)"', text)
        windows = []
        if m:
            rows = _parse_pcf(m.group(1))
            windows = [(t0, t1) for (t0, v, _), (t1, _, _) in zip(rows[:-1], rows[1:]) if v == 1.0]
        m = re.search(r'Type="off-normal" StSchedulingPCF="([^"]+)"', text)
        ranges = [(t, rng) for t, v, rng in _parse_pcf(m.group(1)) if rng] if m else []
        flag = re.search(r'<StVisitSchedulingWindows UpToDate="(\w+)"', text)
        out[int(name.split(":")[3])] = {"windows": windows, "v3pa_ranges": ranges,
                                        "up_to_date": not (flag and flag.group(1).lower() == "false")}
    return out


def read_pointing_file(path):
    """Exposure pointings from an APT pointing file (File > Export > Pointing File).

    Returns one row per line of the report: ``obs``, ``visit``, ``tile``, ``exp`` (filter
    configuration, from 1), ``dith`` (subpixel position, from 1), ``aperture``, ``target``,
    ``ra``/``dec`` (target, deg; 0 for generic targets), ``base_x``/``base_y`` and
    ``dith_x``/``dith_y`` (offsets in the aperture's ideal frame, arcsec), ``v2``/``v3``
    (position of the target in the telescope frame, arcsec), ``idl_x``/``idl_y`` (position of
    the target in the ideal frame), ``level`` and ``type`` (e.g. SCIENCE, PARALLEL, T_ACQ).
    """
    row_re = re.compile(
        r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s+(\d+\s+\S+)\s+"
        + r"([+-]?\d+\.\d+)\s+" * 10 + r"(\S+)\s+(\S+)")
    rows, obs, visit = [], None, None
    for line in Path(path).read_text().splitlines():
        m = re.match(r"^\*\*\s*Visit\s+(\d+):(\d+)", line)
        if m:
            obs, visit = int(m.group(1)), int(m.group(2))
            continue
        m = row_re.match(line)
        if m and obs is not None:
            g = m.groups()
            rows.append({"obs": obs, "visit": visit, "tile": int(g[1]), "exp": int(g[2]), "dith": int(g[3]),
                         "aperture": g[4], "target": g[5], "ra": float(g[6]), "dec": float(g[7]),
                         "base_x": float(g[8]), "base_y": float(g[9]), "dith_x": float(g[10]),
                         "dith_y": float(g[11]), "v2": float(g[12]), "v3": float(g[13]),
                         "idl_x": float(g[14]), "idl_y": float(g[15]), "level": g[16], "type": g[17]})
    return pd.DataFrame(rows)


def read_apt(aptx_path):
    """Parse the NIRCam imaging observations of an APT ``.aptx`` (or extracted ``.xml``) file.

    Returns a DataFrame with one row per observation (not per exposure): number, label, 
    target, ra, dec, module, placement, subpixel positions, primary dither, mosaic size, 
    filter configs, orient constraint, scheduling windows and field-of-regard V3PA ranges.
    """
    # Convert aptx_path into a pathlib.Path
    path = Path(aptx_path)
    # Check whether file is an APT archive rather than extracted XML
    if path.suffix == ".aptx":
        # Open the .aptx file as a ZIP archive
        with zipfile.ZipFile(path) as z:
            # Find the first entry in the archive whose name ends with .xml
            xml_name = [n for n in z.namelist() if n.endswith(".xml")][0]
            # Parse the proposal XML into an element tree; root is the top element,
            # <JWSTProposal>, whose children are the proposal sections (ProposalInformation,
            # Targets, DataRequests, LinkingRequirements, ...)
            root = ET.fromstring(z.read(xml_name))
    else:
        # Parse the XML file from disk (for inputs that are not .aptx)
        root = ET.parse(path).getroot()

    # Proposal ID: from <ProposalInformation><ProposalID>, zero-padded to the 5 digits used in
    # the Visit Planner keys. A file can hold planner data for several IDs (e.g. "00000" before
    # submission, or the ID of a program it was copied from); only the file's own ID is used.
    # Initialize proposal_id to None, representing that it has not yet been found
    proposal_id = None
    # Traverse every element in the XML tree. This searches descendants at every depth
    # rather than only direct children
    for info in root.iter():
        # Check whether this element represents APT proposal metadata
        if _strip(info.tag) == "ProposalInformation":
            # Get the proposal ID text from a direct child named ProposalID
            pid = _child_text(info, "ProposalID")
            # Check that the extracted ID is nonempty and consists entirely of digits
            if pid and pid.strip().isdigit():
                # Convert the proposal ID to an integer and formats it as a five-digit string
                # e.g., 8060 --> "08060"
                proposal_id = f"{int(pid):05d}"
            # Stop searching as soon as the proposal metadata element has been handled
            break
    # Runs if the proposal ID extraction did not find a valid five-digit number
    # This may occur for unsubmitted or incomplete APT files
    if proposal_id is None:  # no ID yet: most frequent planner ID, preferring a real one over "00000"
        # Begin discovering proposal IDs from existing Visit Planner keys
        # E.g., 06541 is obtained from "Visit Planner:06541:001:001"  
        ids = [e.attrib["Name"].split(":")[1] for e in root.iter()
               if _strip(e.tag) == "ToolValue" and e.attrib.get("Name", "").startswith("Visit Planner:")]
        # Remove the placeholder ID "00000"
        real = [i for i in ids if i != "00000"]
        # Choose a proposal ID using fallback rules. If real IDs exist, select the ID that
        # occurs most frequently. If no real IDs exist but some Visit Planner IDs exist, use 
        # "00000". If no Visit Planner data exists, use None.
        proposal_id = max(set(real), key=real.count) if real else ("00000" if ids else None)

    # Create an empty dictionary for target metadata. It will map each APT target ID to
    # (right_ascension, declination)
    targets = {}
    # Traverse all XML elements searching for targets
    for t in root.iter():
        # Check whether this element is an APT target
        if _strip(t.tag) == "Target":
            # Find direct child elements named EquatorialCoordinates
            coords = [c for c in t if _strip(c.tag) == "EquatorialCoordinates"]
            # Proceed only if coordinates were found
            if coords:
                # Create an Astropy SkyCoord from the target's coordinate string
                # Resulting object converts RA to degrees automatically
                c = SkyCoord(coords[0].attrib["Value"], unit=(u.hourangle, u.deg))
                # Store the target's coordinates in the dictionary
                # Example: targets={'NIRCam-Epoch-1a": (53.18130, -27.79252), "NIRCam-Epoch-1b": (...), ...}
                targets[_child_text(t, "TargetID")] = (c.ra.deg, c.dec.deg)

    # Create the list that will become the output table
    # Each item in this list will be one dictionary representing an observation
    rows = []
    # Traverse every element looking for observations
    for obs in root.iter():
        # Skip elements that are not NIRCam observations
        if _strip(obs.tag) != "Observation" or _child_text(obs, "Instrument") != "NIRCAM":
            continue
        # Find descendants representing the NIRCam imaging template
        # This skips NIRCam grism spectroscopy or coronagraphy
        tmpl = [e for e in obs.iter() if _strip(e.tag) == "NircamImaging"]
        # Check whether no NircamImaging template was found. If none found, 
        # skip the observation because it is not a usable NIRCam imaging observation
        if not tmpl:
            continue
        # Use the first matching NIRCam imaging template (there should only be one)
        tmpl = tmpl[0]
        # Obtain the observation's target ID (e.g, "NIRCam-Epoch-1a")
        target_id = _child_text(obs, "TargetID").split(" ", 1)[-1]
        # Create an empty list for filter/readout configurations
        configs = []
        # Traverse the imaging template and all of its descendants
        for fc in tmpl.iter():
            # Check whether the current element is a filter configuration
            if _strip(fc.tag) == "FilterConfig":
                # Begin appending a dictionary describing this filter configuration
                # Add the short- and long-wavelength filters, the readout pattern, 
                # and the numeric exposure-structure values (Groups, Integrations)
                configs.append({
                    "short": _child_text(fc, "ShortFilter"), "long": _child_text(fc, "LongFilter"),
                    "readpatt": _child_text(fc, "ReadoutPattern"),
                    "ngroups": int(_child_text(fc, "Groups")), "nints": int(_child_text(fc, "Integrations")),
                })
        # Orient special requirement: Mode "APA" (aperture PA) or "V3PA"; the midpoint of the
        # allowed range is used (ranges may wrap through 0/360 deg, e.g. 350-10 deg).
        # Initialize orientation data. orient_mode is None until an orient constraint is found
        # orient_deg is np.nan if no valid constraint is found
        orient_mode, orient_deg = None, np.nan
        # Traverse the observation to find orientation requirements
        for o in obs.iter():
            # Process only OrientRange elements using a supported mode. This mode must be
            # "APA" for aperture position angle or "V3PA" for telescope V3 position angle
            if _strip(o.tag) == "OrientRange" and o.attrib.get("Mode") in ("APA", "V3PA"):
                # Read the lower and upper orientation bounds (stripping text units, e.g., "Degrees") 
                lo = float(o.attrib["OrientMin"].split()[0])
                hi = float(o.attrib["OrientMax"].split()[0])
                # Record the constraint mode as "APA" or "V3PA"
                orient_mode = o.attrib["Mode"]
                # Calculate the midpoint of a potentially wrapping orientation range
                orient_deg = (lo + 0.5 * ((hi - lo) % 360.0)) % 360.0
        # Find the mosaic parameter elements in the observation
        mosaic = [e for e in obs.iter() if _strip(e.tag) == "MosaicParameters"]
        # Get the mosaic row and column counts
        nrows = int(_child_text(mosaic[0], "Rows", 1)) if mosaic else 1
        ncols = int(_child_text(mosaic[0], "Columns", 1)) if mosaic else 1
        # Call _visit_planner for this observation. It returns the scheduling windows
        # in MJD and timestamped V3PA field-of-regard ranges
        windows, v3pa_ranges = _visit_planner(obs, proposal_id)
        # Append a dictionary for this observation to rows. This dictionary becomes
        # one pandas DataFrame row
        rows.append({
            "obs": int(_child_text(obs, "Number")), "label": _child_text(obs, "Label"),
            "target": target_id, "ra": targets.get(target_id, (np.nan, np.nan))[0],
            "dec": targets.get(target_id, (np.nan, np.nan))[1],
            "module": _child_text(tmpl, "Module"), "placement": _child_text(tmpl, "TargetPlacement"),
            "primary_dither": _child_text(tmpl, "PrimaryDitherType"),
            "subpixel_positions": _subpixel_positions(tmpl),
            "mosaic": (nrows, ncols), "configs": configs,
            "orient_mode": orient_mode, "orient_deg": orient_deg,
            "windows": windows, "v3pa_ranges": v3pa_ranges,
            "visits": _visit_planner_visits(obs, proposal_id),
        })
    # Convert the list of observation dictionaries into a pandas DataFrame
    # Each dictionary key becomes a column, and each dictionary becomes a row
    obs_table = pd.DataFrame(rows)
    # Store the selected proposal ID as DataFrame metadata rather than as a
    # table column. This metadata can be accessed through: obs_table.attrs["proposal_id"]
    obs_table.attrs["proposal_id"] = proposal_id
    # Compute and store groups of observations that APT says must maintain the same orientation
    obs_table.attrs["same_orient"] = _same_orient_groups(root)
    # Return the completed observation table. Each table row describes one NIRCam imaging
    # observation, and the two APT-derived metadata values remain attached to the DataFrame
    return obs_table


def _same_orient_groups(root):
    """Observation numbers linked by APT SameOrientLink requirements, e.g. [[1, 2]].

    Each <Observation> of a link is written as "<label> (Obs N)"; N is extracted. The link
    Mode (e.g. "Aperture") is not checked: exposures_from_apt copies V3PA within a group,
    which equals a shared aperture PA only when the observations use the same reference aperture.

    Returns
    -------
    groups: list of lists; each inner list contains observation numbers linked by one SameOrientLink
            ex: [[1,2],[4,5,6]]
    """
    # Create an empty list for the extracted groups. Each successful SameOrientLink
    # element will append one inner list to this variable
    groups = []
    # Traverse every element below root, recursively
    for link in root.iter():
        # Check whether the current element is a SameOrientLink
        if _strip(link.tag) == "SameOrientLink":
            # Iterate over the direct children of link. Keep only elements named
            # Observation. Search their text for an observation number. Convert
            # that number to an integer. Add it to nums
            nums = [int(re.search(r"Obs (\d+)", c.text).group(1)) for c in link if _strip(c.tag) == "Observation"]
            # Append this link's observation-number list to groups
            groups.append(nums)
    # Return all identified SameOrient groups. 
    return groups


def _recenter(ra, dec, ra_new, dec_new):
    """Move positions (deg) so that their mean lies at (ra_new, dec_new), keeping their
    tangent-plane offsets from the mean (gnomonic projection about the old and new centres)."""
    # Convert the input RA and dec from degrees to radians, which numpy's trig functions expect
    r, d = np.radians(ra), np.radians(dec)
    # Convert every spherical coordinate into a 3D unit vector and average them to find the
    # direction of the coordinate's mean
    vec = np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)], axis=-1).mean(axis=0)
    # Convert the averaged 3D vector back into the orignal coordinate-system center
    # r0 is the old mean RA and d0 is the old mean dec
    r0, d0 = np.arctan2(vec[1], vec[0]), np.arcsin(vec[2] / np.linalg.norm(vec))
    # Compute the cosine of the angular separation between each point and the old center
    cosc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(r - r0)
    # Compute the gnomonic east-west tangent-plane coordinate xi for each position relative 
    # to the old center
    xi = np.cos(d) * np.sin(r - r0) / cosc
    # Compute the gnomonic north-south tangent-plane coordinate eta for each position relative
    # to the old center
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(r - r0)) / cosc
    # Convert the requested new center coordinate from degrees to radians
    r1, d1 = np.radians(ra_new), np.radians(dec_new)
    # Compute each point's radial distance from the new center in tangent-plane coordinates
    rho = np.hypot(xi, eta)
    # Convert each tangent-plane radius into the corresponding angular distance on the sphere
    c = np.arctan(rho)
    # Suppress numpy floating-point warnings because the final projection formulas may encounter
    # divide-by-zero or invalid values at or near the center
    with np.errstate(invalid="ignore", divide="ignore"):
        # Compute each output dec by applying the inverse gnomonic projection around the new 
        # center, using zero radial offsets at exactly rho=0
        dec_out = np.arcsin(np.cos(c) * np.sin(d1) + np.where(rho > 0, eta * np.sin(c) * np.cos(d1) / rho, 0.0))
        # Compute each output RA around the new center using the tangent-plane offsets and a 
        # two-argument arctangent for the correct angular quadrant
        ra_out = r1 + np.arctan2(xi * np.sin(c), rho * np.cos(d1) * np.cos(c) - eta * np.sin(d1) * np.sin(c))
    # Convert the results back to degrees, wrap RA into the interval [0, 360), and return the new
    # RA and dec arrays
    return np.degrees(ra_out) % 360.0, np.degrees(dec_out)


def exposures_from_apt(aptx_path, *, observations, epoch, year_index=0, start_mjd=None, v3pa=None,
                       center=None, pointing_file=None, dither_overhead_s=91.0, filter_overhead_s=333.0,
                       obs_overhead_s=789.0):
    """Exposure table for selected NIRCam imaging observations of an APT file.

    Parameters
    ----------
    observations : list of int
        APT observation numbers that make up the epoch (e.g. [1, 2]).
    epoch : str
        Label for the epoch (used for stacking and comparison).
    year_index : int
        Which annual scheduling window to use when ``start_mjd`` is not given (0 = first).
    start_mjd : float, optional
        Start time of the first observation. Default: middle of the selected window.
    v3pa : float, optional
        V3 position angle (deg) at the reference point. Default: the midpoint of the APT
        orient constraint (Mode V3PA, or Mode APA converted with the reference aperture's
        V3IdlYAngle), also applied to observations in the same SameOrientLink; otherwise
        the middle of the field-of-regard range on the start date (the nominal roll).
    center : (float, float), optional
        (RA, Dec) in deg to which the selected observations are moved, for simulating the
        same observations of another field. Their targets keep their relative offsets (in
        the tangent plane) and their mean is placed at ``center``. Pass ``start_mjd`` and
        ``v3pa`` as well: the APT scheduling windows and roll ranges belong to the original
        targets.
    pointing_file : str or Path, optional
        The program's APT pointing file (File > Export > Pointing File). Required for
        mosaics and primary dithers: each exposure is then placed at its own pointing (the
        target at the exposure's V2/V3 position in the file), and each mosaic tile (visit) is
        observed in turn, separated by ``obs_overhead_s``.
    dither_overhead_s, filter_overhead_s, obs_overhead_s : float
        Idle time before an exposure at a new subpixel position, before the first
        exposure of a new filter configuration, and between observations (and between the
        visits of a mosaic). Defaults are the values measured in JETS epoch 1 (program 8060,
        DEEP8, 7 groups).

    Notes
    -----
    Exposures are ordered filter configuration by configuration, with all subpixel
    positions of a configuration before the next. Subpixel offsets (< 0.5") are not
    applied to the footprints unless ``pointing_file`` is given. Without it, primary dithers
    and mosaics raise NotImplementedError.
    """
    import pysiaf

    # Read the APT file into an observation table using read_apt()
    apt = read_apt(aptx_path)
    # Select requested observations and sort them (e.g., [5,6])
    sel = apt[apt["obs"].isin(observations)].sort_values("obs")
    # Check whether every requested observation was found
    # Raise an error if not
    if len(sel) != len(observations):
        raise ValueError(f"Observations not found or not NIRCam imaging: {set(observations) - set(sel['obs'])}")
    # Optionally move the selected observations to another field, keeping their relative offsets
    if center is not None:
        sel = sel.copy()
        known = sel["ra"].notna()
        if known.any():
            sel.loc[known, "ra"], sel.loc[known, "dec"] = _recenter(
                sel.loc[known, "ra"].to_numpy(float), sel.loc[known, "dec"].to_numpy(float), *center)
        sel.loc[~known, ["ra", "dec"]] = center   # generic (ToO) targets: no coordinates in APT
    if sel["ra"].isna().any():
        raise ValueError(f"Obs {list(sel.loc[sel['ra'].isna(), 'obs'])} have generic targets without "
                         "coordinates; pass center.")
    # Exposure pointings from the APT pointing file (NIRCam science exposures only)
    pointings = None
    if pointing_file is not None:
        pointings = read_pointing_file(pointing_file)
        pointings = pointings[(pointings["type"] == "SCIENCE") & pointings["aperture"].str.startswith("NRC")]

    # Load the NIRCam SIAF aperture definitions
    siaf = pysiaf.Siaf("NIRCam")

    # Orient constraints as V3PA at each observation's reference point. An explicit constraint
    # on any observation of a SameOrientLink applies to the whole link.
    # Define local helper that converts one observation's orientation constraint to V3PA
    def _constraint_v3pa(row):
        # Check for a direct V3PA constraint
        if row["orient_mode"] == "V3PA":
            # Return the already-calculated midpoint V3PA angle
            return row["orient_deg"]
        # Check for an aperture-position-angle constraint
        if row["orient_mode"] == "APA":
            # Look up the SIAF reference aperture associated with the observation's
            # module and placement
            ref_name = NIRCAM_REFERENCE_APERTURES.get((row["module"], row["placement"]))
            # Convert APA to V3PA in [0-360) deg range (APA = V3PA + V3IdlYAngle)
            return (row["orient_deg"] - siaf[ref_name].V3IdlYAngle) % 360.0 
        # Return None if the observation has neither supported orientation mode
        return None

    # Build a mapping from every APT observation number to its calculated V3PA constraint
    # Rows are iterated from the complete APT table, not just the selected observations
    v3pa_by_obs = {row["obs"]: _constraint_v3pa(row) for _, row in apt.iterrows()}
    # Iterate over the observation groups extracted from APT SameOrientLink elements
    for group in apt.attrs["same_orient"]:
        # Find existing constraint V3PA values already known within this SameOrientLink 
        # group (members with an orient constraint); members without one (None) are skipped.
        known = [v3pa_by_obs[o] for o in group if v3pa_by_obs.get(o) is not None]
        # Continue only if at least one linked observation has a known constraint
        if known:
            # Iterate over every observation in this link
            for o in group:
                # Check whether this observation currently lacks a constraint
                if v3pa_by_obs.get(o) is None:
                    # Copy the first known constraint into the unconstrained observation
                    # This ensures an explicit constraint on one member applies to the entire group
                    v3pa_by_obs[o] = known[0]

    # Initialize the running observation time
    # If start_mjd is provided, all subsequent exposure times are calculated forward
    # from it. If it is None, each observation's first scheduling window will initialize it
    t = start_mjd
    # Create the output list. Each item will become one exposure-table row
    rows = []
    # Iterate over selected observations
    # i_obs is the zero-based observation index; ob is the observation's pandas Series
    for i_obs, (_, ob) in enumerate(sel.iterrows()):
        # Check whether this is not the first observation
        if i_obs > 0:
            # Add inter-observation overhead to the running MJD time
            # The division converts seconds into days because MJD is measured in days
            t += obs_overhead_s / 86400.0
        # Check for unsupported primary dithering or mosaicking
        # primary_dither must be absent or "NONE"; the mosaic dimensions must be exactly (1,1)
        # Exposure pointings of this observation, by visit: {(config index, dither index): (V2, V3)}
        # (from the pointing file), or a single visit at the aperture reference point (None)
        if pointings is not None:
            obs_pt = pointings[pointings["obs"] == ob["obs"]]
            if obs_pt.empty:
                raise ValueError(f"Obs {ob['obs']}: no NIRCam science exposures in the pointing file.")
            visit_plan = [(int(v), {(int(r.exp) - 1, int(r.dith) - 1): (r.v2, r.v3) for r in g.itertuples()})
                          for v, g in obs_pt.groupby("visit", sort=True)]
        elif ob["primary_dither"] not in (None, "", "NONE") or tuple(ob["mosaic"]) != (1, 1):
            # Raise an explicit unsupported-feature error
            raise NotImplementedError(
                f"Obs {ob['obs']}: primary dithers / mosaics need per-exposure offsets; "
                "export the APT pointing file and pass pointing_file."
            )
        else:
            visit_plan = [(1, None)]
        # Visit Planner data of the first visit (for a mosaic, every tile is a visit)
        first_visit = ob["visits"].get(visit_plan[0][0]) if isinstance(ob.get("visits"), dict) else None
        # Check whether no start time has been established
        # This happens only when start_mjd was omitted
        if t is None:
            # Get the list of observing windows (of the first visit, if known)
            windows = first_visit["windows"] if first_visit else ob["windows"]
            # Check whether APT supplised no scheduling windows for this observation
            if not windows:
                # Raise an error instructing the caller to supply start_mjd manually
                raise ValueError(f"Obs {ob['obs']}: no scheduling windows in APT; pass start_mjd.")

            # year_index selects one of the observation's scheduling windows (0 = first). Check
            # it explicitly: an index past the end would otherwise raise an uninformative
            # IndexError, and a negative index would silently select a window counted from the end.
            if not 0 <= year_index < len(windows):
                raise ValueError(
                    f"Obs {ob['obs']}: year_index={year_index} is out of range; the APT file lists "
                    f"{len(windows)} scheduling window(s), so year_index must be 0 to {len(windows) - 1}. "
                    "Alternatively, pass start_mjd."
                )
            # Extract the scheduling-window bounds selected by year_index
            w0, w1 = windows[year_index]
            # Set the observation start to the midpoint of the selected window
            t = 0.5 * (w0 + w1)

        # Look up this observation's SIAF reference aperture
        refname = NIRCAM_REFERENCE_APERTURES.get((ob["module"], ob["placement"]))
        # Check for unsupported module/placement combination
        if refname is None:
            # Raise an error containing the module and placement that lacked a reference aperture
            raise NotImplementedError(f"No reference aperture for {ob['module']}/{ob['placement']}")

        # Check whether the caller supplied a global V3PA override
        if v3pa is not None:
            # Use the caller's V3PA for this observation
            pa_v3 = v3pa
        # Check whether the observation or its SameOrientLink has an APT-derived constraint
        elif v3pa_by_obs.get(ob["obs"]) is not None:
            # Use the constraint-derived V3PA
            pa_v3 = v3pa_by_obs[ob["obs"]]
        # Runs if no explicit or constrained V3PA is available
        else:
            # Keeps field-of-regard ranges whose timestamps are no later than the
            # observation start time. This approximates the roll angle valid on this date
            ranges = [(tt, r) for tt, r in (first_visit["v3pa_ranges"] if first_visit else ob["v3pa_ranges"])
                      if tt <= t]
            # Check whether no applicable field-of-regard range is available
            if not ranges:
                # Request an explicit V3PA because the automatic methods failed
                raise ValueError(f"Obs {ob['obs']}: cannot determine V3PA; pass v3pa.")
            # Use the latest applicable field-of-regard range and calculate its midpoint
            pa_v3 = _range_midpoint(ranges[-1][1])

        # Convert the module setting into a list
        # "ALL" expands to modules "A" and "B"
        # A module such as "A" remains ["A"]
        modules = ["A", "B"] if ob["module"] == "ALL" else [ob["module"]]
        # Build the list of short-wavelength and long-wavelength detectors
        sw_dets = sum((NIRCAM_SW_DETECTORS[m] for m in modules), [])
        lw_dets = sum((NIRCAM_LW_DETECTORS[m] for m in modules), [])
        # Calculate sky footprints for the selected detectors
        # It uses the target's RA and Dec. pa_v3 defines the telescope roll
        # refname identifies the reference SIAF aperture
        # polys is a dictionary with detector name keys and ra/dec corners as values
        # Calculate each detector footprint's center RA, center Dec, rotation,
        # and side length for a pointing (v2v3=None: target at the reference point).
        # ex: geometry(None)["NRCA1"] = (53.200612, -27.804563, 44.432377, 0.017778)
        # These values are (centre RA, centre Dec, rotation, side); cached per pointing
        geom_cache = {}

        def geometry(v2v3):
            if v2v3 not in geom_cache:
                polys = nircam_detector_polygons(ob["ra"], ob["dec"], pa_v3, reference_aperture=refname,
                                                 detectors=sw_dets + lw_dets, v2v3=v2v3)
                geom_cache[v2v3] = {d: polygon_center_rotation(*polys[d]) for d in polys}
            return geom_cache[v2v3]

        # Iterate over the visits (mosaic tiles); later visits start after a slew (obs_overhead_s)
        for i_vis, (visit_no, offsets) in enumerate(visit_plan):
            if i_vis > 0:
                t += obs_overhead_s / 86400.0
            # Iterate over the observation's filter configurations
            # i_cfg is used to determine whether filter overhead is needed
            for i_cfg, cfg in enumerate(ob["configs"]):
                # Check whether this is not the first filter configuration
                if i_cfg > 0:
                    # Add filter-change overhead to the running time (in days)
                    t += filter_overhead_s / 86400.0
                # Look up the readout pattern's parameters
                # nframes: frames per group
                # groupgap: skipped frames between samples
                nframes, groupgap = NIRCAM_READOUT_PATTERNS[cfg["readpatt"]]
                # Calculate the elapsed time represented by one group in seconds
                # This is the duration from one group sample through the next sample's
                # starting point
                # Group time [s]: one group spans nframes averaged frames plus groupgap skipped frames
                # (header keyword TGROUP). Stored in each row; the noise model uses it to compute the
                # integration time, exptime = nints * (ngroups - 1) * tgroup.
                tgroup = (nframes + groupgap) * NIRCAM_TFRAME_FULL
                # t_exp is clock time of one exposure [s]: every frame read, including skipped ones, but
                # with no gap after the last group. Used only to advance the timeline, not for the noise.
                # ngroups * nframes countes all frames actively read
                # (ngroups-1) * groupgap counts skipped frames between groups
                # Multiplying by frame duration gives total seconds
                # nints repeats the duration for the number of integrations
                t_exp = cfg["nints"] * (cfg["ngroups"] * nframes + (cfg["ngroups"] - 1) * groupgap) * NIRCAM_TFRAME_FULL
                # Iterate through every subpixel position
                # The first position starts immediately; later positions receive dither overhead
                n_pos = ob["subpixel_positions"] if offsets is None else \
                    sum(1 for (c, _) in offsets if c == i_cfg)
                for i_pos in range(n_pos):
                    # Check whether this is a later subpixel position
                    if i_pos > 0:
                        # Add subpixel-dither overhead to the running MJD time
                        t += dither_overhead_s / 86400.0
                    # Calculate the exposure midpoint
                    tmid = t + 0.5 * t_exp / 86400.0
                    # Detector geometry at this exposure's pointing
                    geom = geometry(None if offsets is None else offsets[(i_cfg, i_pos)])
                    # Iterate over every selected short- and long-wavelength detector
                    for det in sw_dets + lw_dets:
                        # Choose the filter appropriate for this detector
                        filt = cfg["short"] if det in sw_dets else cfg["long"]
                        # Unpack the detector geometry
                        ra_c, dec_c, rot, side = geom[det]
                        # Construct one output-row dictionary for this exposure/detector pair
                        rows.append({
                            "time": tmid, "ra": ra_c, "dec": dec_c, "rotation": rot, "footprint_side_deg": side,
                            "filter": filt, "channel": nircam_channel(det), "detector": det,
                            "readpatt": cfg["readpatt"], "ngroups": cfg["ngroups"], "nframes": nframes,
                            "nints": cfg["nints"], "tgroup": tgroup, "photmjsr": np.nan,
                            "pixar_sr": siaf_pixel_area_sr(det), "sky_mjysr": np.nan, "epoch": epoch,
                            "apt_obs": ob["obs"], "visit": visit_no, "dither": i_pos + 1, "v3pa": pa_v3,
                        })
                    # Advance the running time by one complete exposure duration
                    # This makes the next subpixel position or filter configuration begin after
                    # the current exposure
                    t += t_exp / 86400.0
    # Convert the accumulated exposure dictionaries into a pandas DataFrame and return it
    return pd.DataFrame(rows)


# ======================================================================================
# Builder 2: MAST keyword search (executed programs, no downloads)
# ======================================================================================

# Header keyword (MAST column) -> exposure-table column.
_MAST_COLUMNS = {
    "expmid": "time", "filter": "filter_kw", "pupil": "pupil_kw", "detector": "detector",
    "readpatt": "readpatt", "ngroups": "ngroups", "nframes": "nframes", "nints": "nints",
    "tgroup": "tgroup", "photmjsr": "photmjsr", "pixar_sr": "pixar_sr", "s_region": "s_region",
    "targprop": "target", "program": "program", "observtn": "observation", "visit": "visit",
    "filename": "filename",
}


def exposures_from_mast(program, *, target_pattern="*", epoch=None, product="cal"):
    """Exposure table of an executed NIRCam imaging program from the MAST JWST keyword service.

    Run this where MAST is reachable. Header values are used as stored at MAST. The MAST
    keyword service does not provide PHOTMJSR or PIXAR_SR (science-extension keywords), and
    the sky level is not a header keyword: ``photmjsr`` and ``sky_mjysr`` are left as NaN
    (fill them from a reference lookup or from ``exposures_from_cal``), and ``pixar_sr`` is
    taken from the SIAF (``siaf_pixel_area_sr``), as in ``exposures_from_apt``.

    This function queries MAST for executed NIRCam exposures, filters the results, fills in 
    certain missing fields where possible, and returns a standardized exposure table

    Parameters
    ----------
    program : int or str
        JWST program ID (e.g. 8060).
    target_pattern : str
        Case-sensitive shell-style pattern on the proposal target name (TARGPROP),
        e.g. "NIRCam-Epoch-1*" for JETS year 1, epoch 1.
    epoch : str, optional
        Epoch label for all rows. Default: program_observation_visit.
    product : str
        File suffix to keep when several product levels are listed ("cal").
    """
    # Import the MAST service client locally
    from astroquery.mast import Mast

    # Define a small helper that performs one MAST query for a given program ID string
    def query(program_value):
        # Build the query parameters. Request all columns, request rows associated with your 
        # program ID
        params = {"columns": "*", "filters": [{"paramName": "program", "values": [program_value]}]}
        # Send the request to MAST's filtered NIRCam service using your query parameters
        # result contains the service response
        result = Mast.service_request("Mast.Jwst.Filtered.Nircam", params)
        # Convert the response to a pandas DataFrame when a result exists
        # If result is None, create an empty DataFrame instead
        out = result.to_pandas() if result is not None else pd.DataFrame()
        # Convert every column name to lowercase so later code can use consistent names
        # regardless of how MAST capitalizes them
        out.columns = [c.lower() for c in out.columns]
        # Return the DataFrame from the query
        return out

    # Query using a five-digit, zero-padded program ID (8060 --> "08060")
    df = query(f"{int(program):05d}")
    # Check whether MAST returned no rows for that form of the ID
    if df.empty:
        # If padded query was empty, retry with the program ID as an unpadded 
        # decimal string (e.g, "8060")
        df = query(str(int(program)))
    # Print the number of rows returned for the requested program
    print(f"MAST: {len(df)} rows for program {program}")
    # Check again after the retry
    if df.empty:
        # Stop with an explanatory error if neither query returned any NIRCam rows
        raise ValueError(f"MAST returned no NIRCam rows for program {program}.")

    # Apply target-name filtering only if MAST returned a targprop column
    if "targprop" in df.columns:
        # Collect the distinct target names as strings and sort them. This list is 
        # retained so it can be included in an error message if the requested pattern
        # matches nothing
        targets = sorted(df["targprop"].astype(str).unique())
        # Keep rows whose target name matches target_pattern. 
        # fnmatch.fnmatchcase(...) performs a case-sensitive shell-style match, where * 
        # matches any sequence of characters and ? matches one character
        df = df[df["targprop"].astype(str).apply(lambda s: fnmatch.fnmatchcase(s, target_pattern))]
        # Print how many rows remain after target filtering
        print(f"MAST: {len(df)} rows match target pattern {target_pattern!r}")
        # Check whether the target filter removed every row
        if df.empty:
            # Raise an error that includes both the requested pattern and the available
            # target names
            raise ValueError(f"No target matches {target_pattern!r}; targets in program {program}: {targets}")
    # Apply product filtering only if the result includes a filename column
    if "filename" in df.columns:
        # Create a boolean mask for filenames containing an underscore followed by the
        # requested product string (e.g., "_cal")
        keep = df["filename"].astype(str).str.contains(f"_{product}")
        # Check whether at least one filename matches
        if keep.any():
            # If there are matches, retain only matching rows
            # If none match, leave df unchanged rather than returning an empty table
            df = df[keep]
        # Print the row count after this product-filtering step
        print(f"MAST: {len(df)} rows after keeping '_{product}' products")
    # Apply the exposure-type filter only if that column exists
    if "exp_type" in df.columns:
        # Keep only rows whose exposure type is exactly NRC_IMAGE
        # This excludes target-acquisition images and other non-science exposures
        df = df[df["exp_type"].astype(str) == "NRC_IMAGE"]
        # Print the remaining row count
        print(f"MAST: {len(df)} rows with EXP_TYPE = NRC_IMAGE")
    # Rename recognized MAST column names to the function's standardized column names
    df = df.rename(columns={k: v for k, v in _MAST_COLUMNS.items() if k in df.columns})

    # Fallbacks for keywords the service may not index.
    # Check whether "time" is missing but both "expstart" and "expend" are present
    # {"expstart", "expend"} <= set(df.columns) means that both required column names are
    # in the DataFrame's columns
    if "time" not in df.columns and {"expstart", "expend"} <= set(df.columns):
        # Create "time" as the midpoint between exposure start and end times
        df["time"] = 0.5 * (df["expstart"].astype(float) + df["expend"].astype(float))
    # Check whether the sky-footprint column is missing but the V1 pointing coordinates and
    # V3 position angle are present
    if "s_region" not in df.columns and {"ra_v1", "dec_v1", "pa_v3"} <= set(df.columns):
        # Create a list of polygon strings, one for each DataFrame row, and assign it
        # to s_region. Call _s_region_from_v1() to calculate a detector's sky polygon 
        # from its detector name, V1 RA and declination, and V3PA. Iterate over detector
        # names, RAs, Decs, and V3PAs. zip aligns values from the columns row by row
        df["s_region"] = [
            _s_region_from_v1(det, ra, dec, pa)
            for det, ra, dec, pa in zip(df["detector"], df["ra_v1"].astype(float),
                                        df["dec_v1"].astype(float), df["pa_v3"].astype(float))
        ]
    # Build a list of required column names that are missing from the DataFrame
    missing = [c for c in ("time", "s_region", "detector", "filter_kw", "ngroups", "nframes", "nints", "tgroup")
               if c not in df.columns]
    # Check whether that list contains any missing fields
    if missing:
        # Raise a KeyError identifying the missing fields and listing the columns that were
        # actually returned
        raise KeyError(f"MAST result lacks {missing}; available columns: {sorted(df.columns)}")

    # Remove duplicate rows that have the same exposure time and detector, then reset the
    # DataFrame index. A detector exposure can appear more than once, for example when the 
    # archive holds reprocessed versions. Which copy is kept is arbitrary, but they share the
    # same pointing and readout
    df = df.drop_duplicates(subset=["time", "detector"]).reset_index(drop=True)

    # PIXAR_SR is not indexed by MAST. Use the nominal pixel area from the SIAF but keep 
    # any value MAST does return.
    # Get the nominal pixel area of each's rows detector from the SIAF
    pixar_siaf = df["detector"].map(siaf_pixel_area_sr)
    # If MAST returned a pixar_sr column, convert it to numbers (missing values become NaN)
    # and replace only the NaN entries with the SIAF value
    if "pixar_sr" in df.columns:
        df["pixar_sr"] = pd.to_numeric(df["pixar_sr"], errors="coerce").fillna(pixar_siaf)
    # Otherwise create the column from the SIAF values
    else:
        df["pixar_sr"] = pixar_siaf
    # Convert the raw columns into the standard exposure-table columns and return the table
    return _finalize_data_rows(df, epoch)


def _s_region_from_v1(detector, ra_v1, dec_v1, pa_v3):
    """S_REGION-style polygon of a detector from the V1 pointing (RA_V1, DEC_V1, PA_V3)."""
    import pysiaf
    from pysiaf.utils import rotations

    # Load the full-frame SIAF aperture of the detector; header names (e.g., NRCALONG) are converted
    # to SIAF names (NRCA5) first
    aper = pysiaf.Siaf("NIRCam")[f"{normalize_detector(detector)}_FULL"]
    # Set the pointing: the telescope axis V1, at (V2,V3)=(0,0), lies at (RA_V1, DEC_V1),
    # with the V3 axis at position angle PA_V3 east of north
    aper.set_attitude_matrix(rotations.attitude(0.0, 0.0, ra_v1, dec_v1, pa_v3))
    # Convert the detector's four corners from the ideal frame to RA and Dec (deg)
    ra, dec = aper.idl_to_sky(*aper.corners("idl"))
    # Format the corners like MAST's S_REGION, so that _finalize_data_rows parses both alike
    return "POLYGON ICRS " + " ".join(f"{r:.8f} {d:.8f}" for r, d in zip(ra, dec))


def _finalize_data_rows(df, epoch):
    """Shared post-processing for MAST and cal-file rows."""
    # Create a copy of the input DataFrame so that the original is not modified
    out = df.copy()
    # For every sky-polygon string (i.e., for each row), parse its RA/Dec corners and
    # calculate its center, rotation, and side length
    geom = out["s_region"].apply(lambda s: polygon_center_rotation(*parse_s_region(s)))
    # Extract ra, dec, rotation, and footprint side length value from each geometry tuple
    out["ra"] = [g[0] for g in geom]
    out["dec"] = [g[1] for g in geom]
    out["rotation"] = [g[2] for g in geom]
    out["footprint_side_deg"] = [g[3] for g in geom]
    # Effective filter of each row: a filter in the pupil wheel (e.g. F162M behind F150W2)
    # defines the bandpass and takes precedence over FILTER; CLEAR or a missing PUPIL keeps
    # FILTER. If there is no pupil_kw column, each row is paired with "" instead.
    out["filter"] = [nircam_filter(f, p) for f, p in zip(out["filter_kw"], out.get("pupil_kw", [""] * len(out)))]
    # Convert each detector name to the standardized SIAF-style name
    out["detector"] = out["detector"].map(normalize_detector)
    # Use the normalized detector name to assign each row to "SW" or "LW"
    out["channel"] = out["detector"].map(nircam_channel)
    # Loop to ensure the three calibration columns exist
    for col in ("photmjsr", "pixar_sr", "sky_mjysr"):
        # Check whether the current column is missing
        if col not in out.columns:
            # Create the missing column and fill it with NaN as the value meaning
            # "not available"
            out[col] = np.nan
    # Check whether the DataFrame lacks the readout-pattern column
    if "readpatt" not in out.columns:
        # Add an empty readout-pattern column for rows that do not provide this information
        out["readpatt"] = ""
    # Check whether the caller explicitly supplied an epoch identifier
    if epoch is not None:
        # Assign the supplied epoch value to every row
        out["epoch"] = epoch
    # If no epoch was supplied, test whether the input DataFrame already lacks an epoch column
    elif "epoch" not in out.columns:
        # Label each row program_observation_visit. A missing column contributes empty strings
        def _label_part(name):
            # Return the named column as strings if it exists; otherwise return an empty-string 
            # Series aligned with out's row index
            return out[name].astype(str) if name in out.columns else pd.Series("", index=out.index)
        # Build each epoch label in program_observation_visit format
        out["epoch"] = _label_part("program") + "_" + _label_part("observation") + "_" + _label_part("visit")
    # Loop over columns that represent integer-value detector-read parameters
    for col in ("ngroups", "nframes", "nints"):
        # Convert the current read parameter column from its existing type to integers
        out[col] = out[col].astype(int)
    # Convert tgroup to a float
    out["tgroup"] = out["tgroup"].astype(float)
    # Return the processed copy of the DataFrame
    return out


# ======================================================================================
# Builder 3: stage-2 cal files (executed programs)
# ======================================================================================


def read_cal_header(path, *, measure_sky=True, sky_method="auto"):
    """Exposure-table row from one NIRCam stage-2 ``_cal.fits`` file.

    sky_method
        "sci": clipped median of the good SCI pixels (images that are not background
        subtracted). "var_poisson": sky = median(VAR_POISSON) * gain * NINTS * (NGROUPS-1) *
        TGROUP / PHOTMJSR, valid also for background-subtracted products, because the
        Poisson variance retains the subtracted background (gain: channel default).
        "auto": "var_poisson" when the SCI median is consistent with zero, else "sci".
        Statistics use the central 1024x1024 pixels, every second pixel.
    """
    # Pixels used for the sky estimate: the central 1024x1024 region of the 2048x2048 detector
    # (away from the 4-pixel reference border and the edges), sampling every second pixel
    # (512x512 = 262,144 pixels). The sky is nearly uniform across a detector and the median is
    # robust to sources, so this sample is representative and much faster to read.
    cut = (slice(512, 1536, 2), slice(512, 1536, 2))
    # Open the FITS file, allowing FITS array data to be accessed without immediately loading
    # everything into memory
    with fits.open(path, memmap=True) as hdul:
        # Assign h0 to the primary-HDU header and h1 to the SCI-extension header
        h0, h1 = hdul[0].header, hdul["SCI"].header
        # One exposure-table row from the header keywords. Required keywords use h[...], so a
        # missing one raises KeyError at once (the row could not be placed or its noise computed
        # without it); optional ones use h.get(..., default). h0 is the primary header (the
        # exposure as a whole), h1 the SCI header (this detector's footprint and calibration).
        row = {
            "time": h0["EXPMID"], "expstart": h0.get("EXPSTART", np.nan), "s_region": h1["S_REGION"],
            "ra_v1": h1.get("RA_V1", np.nan), "dec_v1": h1.get("DEC_V1", np.nan), "pa_v3": h1.get("PA_V3", np.nan),
            "filter_kw": h0["FILTER"],
            "pupil_kw": h0.get("PUPIL", ""), "detector": h0["DETECTOR"], "readpatt": h0.get("READPATT", ""),
            "ngroups": h0["NGROUPS"], "nframes": h0["NFRAMES"], "nints": h0["NINTS"], "tgroup": h0["TGROUP"],
            "photmjsr": h1.get("PHOTMJSR", np.nan), "pixar_sr": h1.get("PIXAR_SR", np.nan),
            "target": h0.get("TARGPROP", ""), "program": h0.get("PROGRAM"), "observation": h0.get("OBSERVTN"),
            "visit": h0.get("VISIT"), "filename": Path(path).name,
        }
        # Check whether sky measurement was requested
        if measure_sky:
            # Sample the SCI image and convert it to a floating-point Numpy array
            sci = np.asarray(hdul["SCI"].data[cut], dtype=float)
            # Calculate a 3-sigma-clipped median of finite (non-NaN) SCI pixels
            # For a file that has not been background-subtracted, this median is the sky level directly
            sci_med = float(sigma_clipped_stats(sci[np.isfinite(sci)], sigma=3.0, maxiters=10)[1])
            # Sky from the Poisson variance. Background subtraction changes SCI but not
            # VAR_POISSON: the pipeline computed the variance from the photons actually detected,
            # sky included, before the background was subtracted, so the sky can be recovered
            # from it. For a pixel with count rate r [DN/s] over the ramp baseline
            # t = (NGROUPS - 1) * TGROUP:
            #   detected electrons N = r * gain * t; Poisson: var(N) = N (in electrons), so the
            #   ramp-fit Poisson variance of the slope of one integration (the stage-1 rate
            #   file's VAR_POISSON) is
            #       var_slope = var(N) / (gain * t)^2 = r / (gain * t)             [(DN/s)^2]
            #   combining NINTS integrations divides it by NINTS, and the photometric step
            #   multiplies the slope by PHOTMJSR, hence the variance by PHOTMJSR^2:
            #       VAR_POISSON = PHOTMJSR^2 * r / (gain * t * NINTS)              [(MJy/sr)^2]
            #   solving for the sky surface brightness, PHOTMJSR * r:
            #       sky = VAR_POISSON * gain * NINTS * t / PHOTMJSR                [MJy/sr]
            # The flat-field factor (close to 1) is neglected. The median over the cut-out gives
            # the typical, sky-dominated pixel rather than one on a source. Non-finite and zero
            # variances (pixels without a valid ramp fit) are dropped, and a cut-out with no
            # valid pixels gives NaN.
            # Initialize the sky variance to NaN
            sky_var = np.nan
            # Check whether the FITS file contains a VAR_POISSON extension
            if "VAR_POISSON" in hdul:
                # Sample the Poisson-variance image using the same central region
                vp = np.asarray(hdul["VAR_POISSON"].data[cut], dtype=float)
                # Retain only finite (non-NaN), positive variance values
                vp = vp[np.isfinite(vp) & (vp > 0)]
                # Determine the NIRCam channel gain from the normalized detector name. The gain
                # is needed to convert variance into count-rate units
                gain = NIRCAM_CHANNEL_DEFAULTS[nircam_channel(normalize_detector(h0["DETECTOR"]))]["gain"]
                # Calculate the exposure ramp duration in seconds. Assume NGROUPS-1 intervals between
                # group reads
                t_ramp = (h0["NGROUPS"] - 1) * h0["TGROUP"]
                # The pipeline combines the NINTS integrations, which divides the Poisson variance
                # by NINTS; multiply by NINTS to recover the per-pixel count rate.
                # Convert median Poisson variance into a sky brightness in MJy/sr. The formula multiples
                # gain, integration count, and ramp time, then divides by PHOTMJSR
                # It becomes NaN if no valid variance pixels remain
                sky_var = (float(np.median(vp)) * gain * h0["NINTS"] * t_ramp / row["photmjsr"]
                           if vp.size else np.nan)
            # Check whether the caller requested automatic sky-estimation selection
            if sky_method == "auto":
                # Set use_var to True only when sky_var is finite and abs(sci_med) is 
                # less than 10% of sky_var, indicating that the science-image median is 
                # close enough to zero for the variance-based estimate to be more appropriate
                use_var = np.isfinite(sky_var) and abs(sci_med) < 0.1 * sky_var
                # Select your sky_method
                sky_method_used = "var_poisson" if use_var else "sci"
            # Select the user-specified sky_method
            else:
                sky_method_used = sky_method
            # Store the selected sky value in the table
            row["sky_mjysr"] = sky_var if sky_method_used == "var_poisson" else sci_med
            # Record which method was used to estimate the sky background
            row["sky_method"] = sky_method_used
    # Return the updated row dictionary
    return row


def exposures_from_cal(paths, *, epoch=None, measure_sky=True, sky_method="auto"):
    """Exposure table from stage-2 NIRCam ``_cal.fits`` files (one row per file)."""
    # Create an empty list that will hold one dictionary for each successfully read exposure
    rows = []
    # Iterate through every FITS file path supplied in paths
    for p in paths:
        try:
            # Read the header and optionally estimate the sky background for the current file
            # Append the resulting row dictionary to rows
            rows.append(read_cal_header(p, measure_sky=measure_sky, sky_method=sky_method))
        # Catch any ordinary Python exception raised while processing the current file
        except Exception as err:
            # Emit a warning identifying the file that failed and the exception that occurred
            # Allows the remaining files to continue processing
            warnings.warn(f"Skipping {p}: {err}")
    # Convert the collected row dictionaries into a pandas DataFrame, finalizing it with _finalize_data_rows
    return _finalize_data_rows(pd.DataFrame(rows), epoch)


def observed_start_and_v3pa(executed, *, reference_aperture="NRCALL_FULL"):
    """Start time and V3PA of an executed visit, for building the matching APT plan.

    Uses the earliest exposure of ``executed`` (columns ``ra_v1``, ``dec_v1``, ``pa_v3`` and
    ``expstart`` or ``time``). Returns (start_mjd, v3pa_at_reference_point), which can be
    passed as ``exposures_from_apt(..., start_mjd=..., v3pa=...)``.

    This is a validation function for the APT builder. It extracts the actual start time and 
    roll from an executed table, so the APT plan can be rebuilt under the conditions that 
    actually occurred. Comparing that rebuilt plan with the executed table then tests the 
    geometry and timing model on its own, without the error of predicting the date and the roll.
    """
    import pysiaf
    from pysiaf.utils import rotations

    # Sort the executed exposure table by its time column from earliest to latest
    # Select the first, earliest row
    first = executed.sort_values("time").iloc[0]
    # Check that the earliest exposure's RA, Dec, and V3PA are finite
    if not np.all(np.isfinite([first["ra_v1"], first["dec_v1"], first["pa_v3"]])):
        raise ValueError("Executed table lacks RA_V1 / DEC_V1 / PA_V3.")
    # Load the NIRCam aperture definitions
    ref = pysiaf.Siaf("NIRCam")[reference_aperture]
    # Construct the telescope attitude matrix from the executed pointing
    att = rotations.attitude(0.0, 0.0, first["ra_v1"], first["dec_v1"], first["pa_v3"])
    # Calculate the V3PA at the selected aperture reference
    v3pa = float(rotations.posangle(att, ref.V2Ref, ref.V3Ref)) % 360.0
    # Choose the visit start time to return
    # Prioritize the "expstart" column if its finite, otherwise fall back to first["time"]
    start = first["expstart"] if "expstart" in executed.columns and np.isfinite(first["expstart"]) else first["time"]
    return float(start), v3pa


# ======================================================================================
# Reference lookup: calibration values a plan does not contain
# ======================================================================================


def reference_lookup(exposures, *, columns=("photmjsr", "sky_mjysr", "pixar_sr")):
    """Median calibration values per (filter, detector) from an executed-data exposure table."""
    # Build a list containing only requested columns that actually exist in "exposures"
    cols = [c for c in columns if c in exposures.columns]
    # Group "detectors" rows by each unique filter/detector combo
    # Limit aggregation to available calibration columns ("cols")
    # Calculate the median of each selected column within every group
    return exposures.groupby(["filter", "detector"])[cols].median().reset_index()


def apply_reference(exposures, lookup, *, by=("filter", "detector"), fallback=("filter",)):
    """Fill NaN calibration columns of ``exposures`` from ``lookup``.

    Values are matched on (filter, detector); where a pair is missing, the median over
    ``fallback`` keys (default: filter) is used. Existing non-NaN values are kept.
    """
    # Create copy so you can add/fill values without change original exposure table
    out = exposures.copy()
    # Get lookup columns that contain values to fill, excluding columns used as match keys
    value_cols = [c for c in lookup.columns if c not in ("filter", "detector")]
    # Go through two matching strategies in order
    for keys in (list(by), list(fallback)):
        # Group lookup rows by current key columns and 
        # get median for each value column in each group
        ref = lookup.groupby(keys)[value_cols].median().reset_index()
        # Match each row in out to the corresponding grouped reference values
        # The left join keeps every exposure row, even if there is no reference match
        # Unmatched values become missing (NaN)
        merged = out[keys].merge(ref, on=keys, how="left")
        for c in value_cols:
            # If output table does not already have calibration column c, 
            # add it and initialize it as missing (NaN)
            if c not in out.columns:
                out[c] = np.nan
            # Create boolean mask identifying rows where output column is missing
            fill = out[c].isna().to_numpy()
            # Fill only those missing rows with matched reference values
            # Existing non-missing values are preserved
            # Specific matching pass runs first (by filter+detector), so fallback
            # pass (filter only) only fills values that are still missing
            out.loc[fill, c] = merged.loc[fill, c].to_numpy()
    # Collect the value columns that still have at least one missing entry
    still = [c for c in value_cols if out[c].isna().any()]
    if still:
        warnings.warn(f"Calibration values still missing for {still}; supply them before simulating.")
    return out


# ======================================================================================
# LightCurveLynx ObsTable and survey construction
# ======================================================================================


def ramp_read_noise(read_noise_cds, ngroups, nframes):
    """Effective per-pixel read noise [e-] of one up-the-ramp fitted integration.

    MULTIACCUM read-noise term of Rauscher et al. (2007, PASP 119, 768, Eq. 1), general to
    JWST H2RG detectors and adopted by the JWST ETC (Pontoppidan et al. 2016):
    sqrt(12 (n-1) / (m n (n+1))) * sigma_read, with n = NGROUPS, m = NFRAMES and
    sigma_read = sigma_CDS / sqrt(2). White read noise only (no 1/f).
    
    The function converts the detector's CDS read noise into the read noise of one 
    fitted ramp. That is the read_noise column LightCurveLynx uses: the noise in 
    the electrons measured over the ramp baseline, in e⁻ per pixel per integration.
    """
    n = np.asarray(ngroups, dtype=float)
    m = np.asarray(nframes, dtype=float)
    if np.any(n < 2):
        raise ValueError("Up-the-ramp fitting requires NGROUPS >= 2.")
    return np.sqrt(12.0 * (n - 1.0) / (m * n * (n + 1.0))) * np.asarray(read_noise_cds, float) / np.sqrt(2.0)


# Define a factory function (function that creates + returns new object) that constructs
# and returns a custom ObsTable class
def _obs_table_class():
    # Import LightCurveLynx's base ObsTable class locally to avoid requiring that package
    # when this module is loaded. NIRCamObsTable will inherit the table behavior, column 
    # management, and survey integration provided by ObsTable
    from lightcurvelynx.obstable.obs_table import ObsTable

    # Create a new NIRCamObsTable subclass of ObsTable
    # This class adapts a JWST/NIRCam exposure table into the columns expected by LightCurveLynx
    class NIRCamObsTable(ObsTable):
        """ObsTable for one NIRCam channel ("SW" or "LW") built from an exposure table.

        ``psf_footprint`` (noise-equivalent area, native pixels) is taken, in order of
        preference, from: a ``psf_footprint`` column; ``psf_nea_pix`` passed here;
        ``config/nircam_psf_nea.yaml`` (STPSF, see scripts/compute_psf_nea.py); and, for
        filters with none of these, the Gaussian approximation 2.266 (FWHM / pixel)^2,
        which underestimates the NEA of the real NIRCam PSF.

        Survey-wide constants (gain, read_noise_cds, dark_current) come from
        config/nircam.yaml for the channel; ``survey_values={...}`` overrides them for this table.
        """
        # Define default survey metadata used by the base ObsTable
        _default_survey_values = {"survey_name": "JWST_NIRCam", "radius": None, "zp_err_mag": 0.0}

        # Define the constructor for a NIRCam exposure table
        def __init__(self, table, *, channel, survey_values=None, psf_fwhm_arcsec=None, psf_nea_pix=None,
                     **kwargs):
            """
            Parameters
            table: input pandas-style exposure table
            channel: either "SW" or "LW"
            survey_values: optional dict overriding survey-wide constants for this table
                (e.g. {"gain": 2.1}; defaults from config/nircam.yaml for the channel)
            psf_fwhm_arcsec: optionally supplies or overrides filter FWHM values in arcsec
            psf_nea_pix: optionally supplies or overrides STPSF NEA values in pixels
            """
            
            channel = channel.upper()
            # Store the normalized channel name on the instance
            self.channel = channel
            # PSF FWHM [arcsec] per filter, used for the Gaussian NEA fallback: the module-wide table
            # (config/nircam.yaml) with any per-instance overrides on top. "or {}" turns the default
            # None into an empty dict; a new dict is built, so overrides never change the module table.
            self.psf_fwhm_arcsec = {**NIRCAM_PSF_FWHM_ARCSEC, **(psf_fwhm_arcsec or {})}
            # STPSF noise-equivalent area [native pixels] per filter, from config/nircam_psf_nea.yaml,
            # with any per-instance overrides on top (same merging as above).
            self.psf_nea_pix = {**NIRCAM_PSF_NEA_PIX, **(psf_nea_pix or {})}
            # Look up the default survey values for this channel in NIRCAM_CHANNEL_DEFAULTS. Expan those 
            # channel defaults into a new dictionary. Explicity set the survey name to include channel
            survey = {**NIRCAM_CHANNEL_DEFAULTS[channel], "survey_name": f"JWST_NIRCam_{channel}"}
            # Apply any caller overrides (survey_values={...}, e.g. a different gain). The default is
            # None rather than {}: a mutable default would be shared between calls.
            survey.update(survey_values or {})
            # Call the parent ObsTable constructor with the exposure table and final survey settings
            # The base constructor initializes its internal table and metadata
            # Remaining keyword arguments, if any, are forwarded unchanged
            super().__init__(table, **survey, **kwargs)

        # Define a hook used by the base ObsTable machinery to calculate missing noise-related columns
        # Recieves no explicit arguments because it operates on self and the instance's internal table
        def _derive_noise_columns(self):
            """
            This method turns the exposure table into the per-row inputs of LightCurveLynx's 
            noise model. It is never called directly: ObsTable.__init__ calls it after the survey 
            values are set.
            """

            # Retrieve LightCurveLynx's internal observation table and assign it the short name t
            # Subsequent operations read and add derived columns through this DataFrame
            t = self._table
            # Begin validation for the two calibration columns required by several later calculations
            for col in ("photmjsr", "pixar_sr"):
                # Check whether any row in the current column contains a pandas missing value
                if t[col].isna().any():
                    # Raise an error if a required calibration value is missing
                    raise ValueError(f"Column {col!r} has NaNs; fill it with apply_reference().")
            # Get the detector gain for every row in the table
            gain = self.get_value_per_row("gain")
            # Convert each pixel solid angle from steradians into an approximate side length in arcseconds
            pixel_scale = np.sqrt(t["pixar_sr"].to_numpy()) * (180.0 / np.pi) * 3600.0
            # Check whether an exposure-time column already exists
            # Existing values are preserved; the function derives them only when absent
            if "exptime" not in t.columns:
                # Calculate total integration exposure time in seconds
                self.add_column("exptime", t["nints"] * (t["ngroups"] - 1) * t["tgroup"])
            # Copy the finalized exposure-time column into a numpy array
            exptime = t["exptime"].to_numpy(float)
            # Check whether the table already has a nexposure column
            # The name nexposure is used by LightCurveLynx for the number of independent integrations
            # that contribute read noise (different naming conventions from JWST)
            if "nexposure" not in t.columns:
                # Sets nexposure to nints, because each integration contributes independent read noise
                self.add_column("nexposure", t["nints"].to_numpy())
            # Check whether effective read noise was already supplied
            if "read_noise" not in t.columns:
                # Calculates effective read noise using the configured CDS noise
                self.add_column("read_noise", ramp_read_noise(self.survey_values["read_noise_cds"],
                                                              t["ngroups"], t["nframes"]))
            # Check whether the row-wise zeropoint was already supplied
            if "zp" not in t.columns:
                # Calculate zp, the flux in nJy per detected electron over the full exposure
                self.add_column("zp", t["photmjsr"].to_numpy() * t["pixar_sr"].to_numpy() * 1e15 / (gain * exptime))
            # Check whether sky background in electrons was already supplied
            if "sky_bg_e" not in t.columns:
                # Check for missing sky surface-brightness values
                if t["sky_mjysr"].isna().any():
                    # Raise an error if sky brightness is missing and direct the caller to fill it
                    raise ValueError("Column 'sky_mjysr' has NaNs; fill it with apply_reference().")
                # Convert MJy/sr sky surface brightness into sky electrons per pixel
                sky_e = t["sky_mjysr"].to_numpy() / t["photmjsr"].to_numpy() * gain * exptime
                # Store sky electrons while preventing negative values
                self.add_column("sky_bg_e", np.clip(sky_e, 0.0, None))
            # Check whether PSF footprint/NEA was already supplied for every row
            if "psf_footprint" not in t.columns:
                # Map each filter to a configured NEA and create a writable floating-point array
                # Unconfigured filters map to NaN
                nea = np.array(t["filter"].map(self.psf_nea_pix), dtype=float)  # writable copy
                # Create a boolean mask for rows requiring the Gaussian fallback
                gaussian = np.isnan(nea)
                # Run fallback processing only if at least one row lacks a STPSF NEA
                if gaussian.any():
                    # Map each filter to FWHM in arcseconds
                    fwhm = t["filter"].map(self.psf_fwhm_arcsec).to_numpy(dtype=float)
                    # Find fallback rows that lack both an NEA and an FWHM
                    missing = sorted(set(t.loc[gaussian & np.isnan(fwhm), "filter"]))
                    # Check whether the fallback is unusable for some filters
                    if missing:
                        # Raise an error listing filters with neither a configured NEA nor enough FWHM data
                        raise ValueError(f"No PSF NEA or FWHM for {missing}")
                    # Calculate the Gaussian NEA in native pixels for fallback rows
                    nea[gaussian] = GAUSSIAN_NEA_FACTOR * (fwhm[gaussian] / pixel_scale[gaussian]) ** 2
                    # Issue a warning that the fallback was used
                    warnings.warn(
                        f"No STPSF noise-equivalent area for {sorted(set(t.loc[gaussian, 'filter']))}; "
                        "using the Gaussian approximation, which underestimates the NEA (and hence "
                        "the noise). Run scripts/compute_psf_nea.py to create config/nircam_psf_nea.yaml."
                    )
                # Store the final NEA array
                self.add_column("psf_footprint", nea)
    # Return the constructed sublass from _obs_table_class()
    return NIRCamObsTable


def nircam_footprint(exposures, *, active_pixels=NIRCAM_ACTIVE_PIXELS):
    """Square single-detector footprint sized from the exposures' polygon side lengths.
    This function creates a LightCurveLynx detector footprint from an exposure table. 
    exposures provides detector geometry values, and active_pixels specifies the detector
    side length in active pixels
    """
    from lightcurvelynx.astro_utils.detector_footprint import DetectorFootprint
    # Find the median detector side length in degrees and convert it to a float
    side = float(np.median(exposures["footprint_side_deg"]))
    # Create and return a square sky footprint with a pixel scale derived from the median 
    # side length
    return DetectorFootprint.from_sky_rect(side, side, pixel_scale=side * 3600.0 / active_pixels)


def build_nircam_surveys(exposures, passbands, *, err_scale=None, channels=("SW", "LW"),
                         survey_values=None, **table_kwargs):
    """One SurveyInfo per NIRCam channel present in ``exposures``.

    ``err_scale`` (e.g. {"SW": 1.3, "LW": 1.2}) multiplies the modeled errors; calibrate
    it so that predicted depths match measured ones.

    ``survey_values`` overrides survey-wide constants (gain, read_noise_cds, dark_current,
    zp_err_mag, ...; defaults from config/nircam.yaml), either for all channels
    (e.g. {"zp_err_mag": 0.01}) or per channel, like ``err_scale``
    (e.g. {"SW": {"gain": 2.08}, "LW": {"gain": 1.84}}); a dict whose keys are all channel
    names is read as per channel. A column of the same name in ``exposures`` takes
    precedence over a survey value, row by row. Other ``**table_kwargs`` are passed to each
    NIRCamObsTable (e.g. ``psf_nea_pix``).

    This is the function you call to go from an exposure table to LightCurveLynx. It returns 
    a list of SurveyInfo objects, one per channel present in the table. That list is passed 
    directly to simulate_lightcurves:
    surveys = js.build_nircam_surveys(table, passbands)            # [SurveyInfo SW, SurveyInfo LW]
    res = simulate_lightcurves(model, n, surveys, ...)
    A SurveyInfo bundles three things LightCurveLynx needs for each survey: the observation 
    table (NIRCamObsTable, with its footprint), the passbands, and the noise model.
    """
    from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
    from lightcurvelynx.survey_info import SurveyInfo

    # Create and retrieve the custom NIRCamObsTable class
    cls = _obs_table_class()
    # Convert a falsey err_scale, such as None, into an empty dictionary
    err_scale = err_scale or {}
    # Convert a falsey survey_values, such as None, into an empty dictionary
    survey_values = survey_values or {}
    # Per-channel overrides if every key is a channel name, e.g. {"SW": {...}, "LW": {...}}.
    # Determine whether all supplied override keys are channel names and therefore
    # represnt per-channel settings
    per_channel = bool(survey_values) and set(survey_values) <= {"SW", "LW"}
    # Initialize the list that will hold one SurveyInfo object per channel
    surveys = []
    # Iterate over the requested channel names
    for ch in channels:
        # Filter the exposure table to the current channel and create a clean,
        # zero-based row index
        sub = exposures[exposures["channel"] == ch].reset_index(drop=True)
        # Check whether the exposure table contains any rows for this channel
        if sub.empty:
            # Skip channels with no matching exposures
            continue
        # Select channel-specific overrides for per-channel configuration or shared
        # overrides for global configuration
        ch_values = survey_values.get(ch, {}) if per_channel else survey_values
        # Create the channel-specific observation table with its detector footprint and 
        # selected survey values
        ot = cls(sub, channel=ch, detector_footprint=nircam_footprint(sub), survey_values=ch_values,
                 **table_kwargs)
        # Build a SurveyInfo object and append it to the result list
        surveys.append(SurveyInfo(obstable=ot, passbands=passbands,
                                  noise_model=PoissonFluxNoiseModel(err_scale=err_scale.get(ch, 1.0))))
    # Return the list of channel-specific SurveyInfo objects
    return surveys


# ======================================================================================
# Diagnostics and post-processing
# ======================================================================================


def five_sigma_depth(survey_info, *, by=("epoch", "filter")):
    """Single-exposure 5-sigma point-source depth (AB) implied by the noise model.

    Returns (per-row table, summary by ``by``). A stack of N overlapping exposures of
    equal depth reaches m5_single + 1.25 log10(N).

    This function is a diagnostic. It asks the survey's own noise model how faint a 
    point source can be and still be detected at 5σ in a single exposure. It is the 
    quickest check that the noise inputs are sensible, because the result can be compared 
    with published or measured depths. It does not affect the simulations.
    """
    # Retrieve the observation table contained in the SurveyInfo object
    ot = survey_info.obstable
    # Create a numpy array containing the index of every row in the internal
    # observation table
    idx = np.arange(len(ot._table))
    # Compute the predicted flux uncertainty in nJy for each row using a zero-flux source
    sigma = survey_info.noise_model.compute_flux_error(np.zeros(len(idx)), obs_table=ot, indices=idx)
    # Copy the observation table and add each row's flux uncertainty and five-sigma AB magnitude
    # The constant 31.4 is the AB zeropoint for fluxes in nJy
    rows = ot._table.assign(sigma_njy=sigma, m5_single=31.4 - 2.5 * np.log10(5.0 * sigma))
    # Group the per-row depth results by the columns specified in "by"
    # Calculate the median five-sigma depth, median flux uncertainty, and row count within each group
    # Convert grouping columns from a DataFrame index back into ordinary columns
    summary = (rows.groupby(list(by))
               .agg(m5_single=("m5_single", "median"), sigma_njy=("sigma_njy", "median"), n_rows=("m5_single", "size"))
               .reset_index())
    # Return the per-row depth table and the grouped depth summary
    return rows, summary


def compare_exposure_tables(planned, executed, *, keys=("filter", "detector")):
    """Compare a planned (APT) and an executed (MAST/cal) exposure table.

    Returns a per-(filter, detector) table of exposure counts, mean pointing offset
    [arcsec], rotation difference [deg, mod 90] and mean time difference [days].

    This function produces every plan-versus-execution number for the validation.
    It takes two exposure tables from any builders and returns one row per (filter, detector), 
    with exposure counts and the differences in position, rotation and time.
    """
    # Define a nested helper that summarizes one exposure table
    def summarize(df):
        # Group exposure rows using the configured key columns
        g = df.groupby(list(keys))
        # Compute each group's mean sky position from its RA and Dec
        c = g.apply(lambda d: unit_mean(SkyCoord(d["ra"].to_numpy() * u.deg, d["dec"].to_numpy() * u.deg)),
                    include_groups=False)
        # Build a summary containing exposure count, mean center, median rotation, and 
        # mean time for each group
        return pd.DataFrame({"n": g.size(), "center": c, "rotation": g["rotation"].median(), "time": g["time"].mean()})

    # Create separate planned and executed summary tables
    p, e = summarize(planned), summarize(executed)
    # Outer-join the summaries so groups present in only one table are retained
    j = p.join(e, lsuffix="_plan", rsuffix="_exec", how="outer")
    # Identify groups that contain valid sky centers in both summaries
    both = j["center_plan"].notna() & j["center_exec"].notna()
    # Initalize the pointing-offset column with NaN for unmatched groups
    j["offset_arcsec"] = np.nan
    # Calculate the angular separation in arcseconds between planned and 
    # executed centers for matched groups
    j.loc[both, "offset_arcsec"] = [a.separation(b).arcsec for a, b in zip(j.loc[both, "center_plan"], j.loc[both, "center_exec"])]
    # Calculate the wrapped rotation difference using a 90-degree period
    d = (j["rotation_plan"] - j["rotation_exec"]) % 90.0
    # Convert differences larger than 45 degrees into their equivalent signed
    # difference between -45 and 45 degrees
    j["d_rotation_deg"] = np.where(d > 45, d - 90, d)
    # Calculate planned minus executed mean time in days
    j["d_time_days"] = j["time_plan"] - j["time_exec"]
    # Remove the internal center columns and convert the join keys back into
    # normal DataFrame columns before returning
    return j.drop(columns=["center_plan", "center_exec"]).reset_index()


def stack_epochs(lightcurve, *, epoch_col="epoch", flux_col="flux"):
    """Inverse-variance combine one object's exposures within each (epoch, filter).

    Simulate with ``obstable_save_cols=["epoch"]``. Approximates photometry on the stacked
    mosaic of each epoch; ignores pixel covariance from drizzling.
    """
    # Convert the input lightcurve, which may be another table-like object, into a 
    # pandas DataFrame
    lc = pd.DataFrame(lightcurve)
    # Remove rows with non-finite fluxes or missing, zero, or negative flux uncertainties
    lc = lc[np.isfinite(lc[flux_col]) & (lc["fluxerr"] > 0)]
    # Calculate each valid exposure's inverse-variance weight, giving more precise
    # measurements larger weights
    w = 1.0 / lc["fluxerr"] ** 2
    # Add temporary weighted-flux and weighted-time columns, then group exposures by 
    # epoch and filter
    g = lc.assign(_w=w, _wf=w * lc[flux_col], _wt=w * lc["mjd"]).groupby([epoch_col, "filter"])
    # Sum weights and weighted quantities for each group while counting the number of exposures
    out = g.agg(_w=("_w", "sum"), _wf=("_wf", "sum"), _wt=("_wt", "sum"), nexp=("_w", "size"))
    # Calculate the inverse-variance-weighted combined flux for each epoch and filter
    out[flux_col] = out["_wf"] / out["_w"]
    # Calculate the propagated uncertainty of the weighted combined flux
    out["fluxerr"] = 1.0 / np.sqrt(out["_w"])
    # Calculate the inverse-variance-weighted mean observation time for each group
    out["mjd"] = out["_wt"] / out["_w"]
    # Return the selected result columns as a sorted table ordered chronologically by MJD
    return out[["mjd", flux_col, "fluxerr", "nexp"]].reset_index().sort_values("mjd", ignore_index=True)
