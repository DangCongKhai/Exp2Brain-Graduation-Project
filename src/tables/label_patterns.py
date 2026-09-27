"""Shared banner and cell regexes used by chrome and table classification."""

from __future__ import annotations

import re


CONTRAST_OPERATOR = re.compile(
    r"(?:>|<|≥|≤|>=|<=|vs\.?|versus|\bminus\b|\bcontrasted\b|"
    r"compared\s+to|compared\s+with|than\s+to)",
    re.I,
)
# AD vs CN, SR > HC, Negative minus Neutral, PD compared to controls,
# Regions responding more to faces than to objects
CONTRAST_SIDES = re.compile(
    r"(?i)^(.+?)\s*(?:>|<|≥|≤|>=|<=|vs\.?|versus|\bminus\b|"
    r"compared\s+to|compared\s+with|than\s+to)\s*(.+)$"
)
# All-Rest, Graphic-Rest (PMID 25552613). Not Sub-gyral / pre-SMA.
CONDITION_VS_REST = re.compile(r"(?i)^(.+?)\s*[–—−-]\s*rest$")
REST_VS_CONDITION = re.compile(r"(?i)^rest\s*[–—−-]\s*(.+)$")
# Main effect of ownership / Main effects of BLOCK
MAIN_EFFECT = re.compile(r"(?i)\bmain\s+effects?\s+of\s+\S")

STATS_CLAUSE = re.compile(  # Use for strip_stats_clauses()
    r"(?i)(?:,\s*)?(?:"
    r"(?:^|[\s,;])p\s*[<>=]\s*\S+"  # p < 0.05 in "AD vs CN, p < 0.05"
    r"|(?:^|[\s,;])k\s*[<>=]\s*\S+"  # k > 10 (cluster size)
    r"|(?:^|[\s,;])df\s*=\s*\S+"  # df = 3,727 (degrees of freedom)
    r")"
)
ANATOMY = re.compile(
    r"(?i)\b("
    r"gyrus|gyri|gyurs|cortical|subcortical|sub-cortical|cortex|lobe|lobule|precuneus|cuneus|insula|putamen|"
    r"pallidum|pallidus|tectum|globus|caudate|thalamus|cerebellum|culmen|hippocampus|amygdala|sulcus|"
    r"temporal|frontal|prefrontal|lateral|parietal|occipital|cingulate|premotor|angular|"
    r"sma|sii|fef"
    r")\b"
)
REGION_ABBREV = re.compile(
    r"(?i)^(sma|sii|fef|m1|s1|s2|ba\d{1,2}|ipl|tpj|spl|ifg|pmd)a?$"
)
HEMISPHERE = re.compile(
    r"(?i)^\(?\s*(left|right|l|r)\s+hemispheres?\s*\)?$"
)

MIDLINE = re.compile(
    r"(?i)\b(midline|midline\s+plane)\b"
)
SIGN_TAIL = re.compile(
    r"(?i)\b(positive|negative)\s+"
    r"(correlations?|activations?|deactivations?|effects?|responses?)\b"
)
LETTERED = re.compile(r"(?i)^\(?\s*[a-h]\s*\)?\.?$")
CLUSTER = re.compile(r"(?i)^clusters?\s*\d+$")
LETTER_ID = re.compile(r"(?i)([a-h])")

SUBSECTION_LIKE = re.compile(r"^\(\s*([ivxlcdm]+|\d+)\s*\)", re.I)

# Whole banner is a short parenthetical alias, e.g. "(SF-W>AF-W)"
ABBREV_SECTION = re.compile(r"^\([^)]{1,40}\)$")
PARTICIPANT_BANNER = re.compile(
    r"(?i)^\(?\s*(participant|subject|patient|sub)\s*[:.]?\s*\d+"
)
NETWORK_BANNER = re.compile(
    r"(?i)\b("
    r"networks?|admn|ipdmn|spdmn|lvcen|rvcen|"
    r"default[\s-]*mode|salience\s+network|central\s+executive|"
    r"sensorimotor|auditory|frontoparietal|"
    r"visual-?\d|"
    r"\b(?:cen|srn|vn|rsn|fpn|smn|tn|sn)\b"
    r")\b"
)
ANATOMY_IN_CELL = re.compile(
    r"(?i)\b(gyrus|gyurs|cortical|opercularis|subcortical|sub-cortical|cortex|lobe|lobule|precuneus|cuneus|insula|putamen|"
    r"pallidum|pallidus|tectum|globus|caudate|thalamus|cerebellum|culmen|hippocampus|amygdala|sulcus|"
    r"temporal|frontal|prefrontal|central|lateral|parietal|occipital|cingulate|limbic|cerebellum|angular)\b"
)
LETTERED_PEER_PREFIX = re.compile(r"^\(\s*[a-h]\s*\)\s*", re.I) # Ex: (A)
 