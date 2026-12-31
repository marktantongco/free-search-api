"""Validation and normalization for search region identifiers.

Regions are deliberately restricted to ISO country and language codes.  They are
used to construct host names as well as query parameters, so accepting arbitrary
strings here would allow URL/host injection.
"""

from __future__ import annotations

import re

# ISO 3166-1 alpha-2 country codes.
COUNTRY_CODES = frozenset(
    """
    AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ
    BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR BS BT BV BW BY BZ
    CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ
    DE DJ DK DM DO DZ EC EE EG EH ER ES ET FI FJ FK FM FO FR
    GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY
    HK HM HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP
    KE KG KH KI KM KN KP KR KW KY KZ LA LB LC LI LK LR LS LT LU LV LY
    MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT MU MV MW MX MY MZ
    NA NC NE NF NG NI NL NO NP NR NU NZ OM PA PE PF PG PH PK PL PM PN PR
    PS PT PW PY QA RE RO RS RU RW SA SB SC SD SE SG SH SI SJ SK SL SM SN
    SO SR SS ST SV SX SY SZ TC TD TF TG TH TJ TK TL TM TN TO TR TT TV TW
    TZ UA UG UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT ZA ZM ZW
    """.split()
)

# ISO 639-1 language codes.  Keep this as an allowlist rather than trying to
# validate a locale with a permissive regular expression.
LANGUAGE_CODES = frozenset(
    """
    aa ab ae af ak am an ar as av ay az ba be bg bh bi bm bn bo br bs
    ca ce ch co cr cs cu cv cy da de dv dz ee el en eo es et eu fa ff fi
    fj fo fr fy ga gd gl gn gu gv ha he hi ho hr ht hu hy hz ia id ie ig
    ii ik io is it iu ja jv ka kg ki kj kk kl km kn ko kr ks ku kv kw ky
    la lb lg li ln lo lt lu lv mg mh mi mk ml mn mr ms mt my na nb nd ne
    ng nl nn no nr nv nw ny oc oj om or os pa pi pl ps pt qu rm rn ro ru
    rw sa sc sd se sg si sk sl sm sn so sq sr ss st su sv sw ta te tg th
    ti tk tl tn to tr ts tt ug uk ur uz ve vi vo wa wo xh yi yo za zh zu
    """.split()
)

_REGION_PART = re.compile(r"^[a-z0-9]+$")
# These are the languages historically accepted by split_region().  Keeping
# this hint preserves inputs such as pt-BR and br-pt, where both codes can also
# be valid country codes.
_COMMON_LANGUAGES = frozenset(
    {"en", "de", "fr", "es", "it", "pt", "nl", "ru", "ja", "zh", "ko", "hi", "ar", "pl", "tr", "sv"}
)


def normalize_region(region: str) -> str:
    """Return a canonical ``country-language`` region.

    Both documented ``country-language`` and common ``language-country`` input
    are accepted, as are bare language codes (which default to the US).  A
    ``ValueError`` is raised for malformed or unsupported values.
    """

    if not isinstance(region, str):
        raise ValueError("region must be a string")
    value = region.strip().lower().replace("_", "-")
    if not value or len(value) > 40:
        raise ValueError("region must be a valid country-language code")
    parts = value.split("-")
    if len(parts) not in (1, 2) or any(not _REGION_PART.fullmatch(part) for part in parts):
        raise ValueError("region must be a valid country-language code")

    if len(parts) == 1:
        lang = parts[0]
        if lang not in LANGUAGE_CODES:
            raise ValueError(f"unsupported region language: {lang}")
        return f"us-{lang}"

    first, second = parts
    # Preserve the previously supported language-country interpretation for
    # common locales such as pt-BR and en-US, without accepting arbitrary codes.
    if first in _COMMON_LANGUAGES and second not in _COMMON_LANGUAGES and second.upper() in COUNTRY_CODES:
        return f"{second}-{first}"
    # Prefer the documented country-language order when both interpretations
    # are possible (for example de-de).  Otherwise use the valid locale pair.
    if first.upper() in COUNTRY_CODES and second in LANGUAGE_CODES:
        return f"{first}-{second}"
    if second.upper() in COUNTRY_CODES and first in LANGUAGE_CODES:
        return f"{second}-{first}"
    raise ValueError(f"unsupported region: {region}")


def split_region(region: str) -> tuple[str, str]:
    """Return validated ``(country, language)`` components."""

    country, lang = normalize_region(region).split("-", 1)
    return country, lang
