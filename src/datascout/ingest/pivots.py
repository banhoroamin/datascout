"""Détecteur hybride (nom de colonne + valeurs) de clés de pivot joignables."""

from __future__ import annotations

import re
import unicodedata

from datascout.ingest.models import PivotType

# Expressions régulières des clés françaises & internationales
RE_SIRET = re.compile(r"^\d{14}$")
RE_SIREN = re.compile(r"^\d{9}$")
RE_NAF = re.compile(r"^\d{2}\.?\d{2}[A-Za-z]$")
RE_INSEE = re.compile(r"^(?:0[1-9]|[1-8]\d|9[0-5]|2[ABab]|97[1-6]|98[4678])\d{3}$")
RE_DEPT = re.compile(r"^(?:0?[1-9]|[1-8]\d|9[0-5]|2[ABab]|97[1-6])$")
RE_YEAR = re.compile(r"^(?:18|19|20)\d{2}$")
RE_DATE_STR = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?|\d{2}/\d{2}/\d{4}|\d{4}/\d{2}/\d{2}|\d{4}-\d{2})$"
)

# Table de correspondance ISO 3166-1 alpha-2 (+ codes Eurostat EL/UK/XK) -> alpha-3 canonique
ISO2_TO_ISO3: dict[str, str] = {
    "AF": "AFG", "AL": "ALB", "DZ": "DZA", "AD": "AND", "AO": "AGO", "AG": "ATG", "AR": "ARG",
    "AM": "ARM", "AU": "AUS", "AT": "AUT", "AZ": "AZE", "BS": "BHS", "BH": "BHR", "BD": "BGD",
    "BB": "BRB", "BY": "BLR", "BE": "BEL", "BZ": "BLZ", "BJ": "BEN", "BT": "BTN", "BO": "BOL",
    "BA": "BIH", "BW": "BWA", "BR": "BRA", "BN": "BRN", "BG": "BGR", "BF": "BFA", "BI": "BDI",
    "CV": "CPV", "KH": "KHM", "CM": "CMR", "CA": "CAN", "CF": "CAF", "TD": "TCD", "CL": "CHL",
    "CN": "CHN", "CO": "COL", "KM": "COM", "CG": "COG", "CD": "COD", "CR": "CRI", "CI": "CIV",
    "HR": "HRV", "CU": "CUB", "CY": "CYP", "CZ": "CZE", "DK": "DNK", "DJ": "DJI", "DM": "DMA",
    "DO": "DOM", "EC": "ECU", "EG": "EGY", "SV": "SLV", "GQ": "GNQ", "ER": "ERI", "EE": "EST",
    "SZ": "SWZ", "ET": "ETH", "FJ": "FJI", "FI": "FIN", "FR": "FRA", "GA": "GAB", "GM": "GMB",
    "GE": "GEO", "DE": "DEU", "GH": "GHA", "GR": "GRC", "EL": "GRC", "GD": "GRD", "GT": "GTM",
    "GN": "GIN", "GW": "GNB", "GY": "GUY", "HT": "HTI", "HN": "HND", "HU": "HUN", "IS": "ISL",
    "IN": "IND", "ID": "IDN", "IR": "IRN", "IQ": "IRQ", "IE": "IRL", "IL": "ISR", "IT": "ITA",
    "JM": "JAM", "JP": "JPN", "JO": "JOR", "KZ": "KAZ", "KE": "KEN", "KI": "KIR", "KP": "PRK",
    "KR": "KOR", "KW": "KWT", "KG": "KGZ", "LA": "LAO", "LV": "LVA", "LB": "LBN", "LS": "LSO",
    "LR": "LBR", "LY": "LBY", "LI": "LIE", "LT": "LTU", "LU": "LUX", "MG": "MDG", "MW": "MWI",
    "MY": "MYS", "MV": "MDV", "ML": "MLI", "MT": "MLT", "MH": "MHL", "MR": "MRT", "MU": "MUS",
    "MX": "MEX", "FM": "FSM", "MD": "MDA", "MC": "MCO", "MN": "MNG", "ME": "MNE", "MA": "MAR",
    "MZ": "MOZ", "MM": "MMR", "NA": "NAM", "NR": "NRU", "NP": "NPL", "NL": "NLD", "NZ": "NZL",
    "NI": "NIC", "NE": "NER", "NG": "NGA", "MK": "MKD", "NO": "NOR", "OM": "OMN", "PK": "PAK",
    "PW": "PLW", "PS": "PSE", "PA": "PAN", "PG": "PNG", "PY": "PRY", "PE": "PER", "PH": "PHL",
    "PL": "POL", "PT": "PRT", "QA": "QAT", "RO": "ROU", "RU": "RUS", "RW": "RWA", "KN": "KNA",
    "LC": "LCA", "VC": "VCT", "WS": "WSM", "SM": "SMR", "ST": "STP", "SA": "SAU", "SN": "SEN",
    "RS": "SRB", "SC": "SYC", "SL": "SLE", "SG": "SGP", "SK": "SVK", "SI": "SVN", "SB": "SLB",
    "SO": "SOM", "ZA": "ZAF", "SS": "SSD", "ES": "ESP", "LK": "LKA", "SD": "SDN", "SR": "SUR",
    "SE": "SWE", "CH": "CHE", "SY": "SYR", "TW": "TWN", "TJ": "TJK", "TZ": "TZA", "TH": "THA",
    "TL": "TLS", "TG": "TGO", "TO": "TON", "TT": "TTO", "TN": "TUN", "TR": "TUR", "TM": "TKM",
    "TV": "TUV", "UG": "UGA", "UA": "UKR", "AE": "ARE", "GB": "GBR", "UK": "GBR", "US": "USA",
    "UY": "URY", "UZ": "UZB", "VU": "VUT", "VA": "VAT", "VE": "VEN", "VN": "VNM", "YE": "YEM",
    "ZM": "ZMB", "ZW": "ZWE", "HK": "HKG", "MO": "MAC", "PR": "PRI", "RE": "REU", "GP": "GLP",
    "MQ": "MTQ", "GF": "GUF", "YT": "MYT", "NC": "NCL", "PF": "PYF", "XK": "XKX",
}

ISO_ALPHA2: frozenset[str] = frozenset(ISO2_TO_ISO3.keys() | {"EU"})

ISO_ALPHA3: frozenset[str] = frozenset(
    {
        "AFG", "ALB", "DZA", "AND", "AGO", "ATG", "ARG", "ARM", "AUS", "AUT", "AZE", "BHS", "BHR",
        "BGD", "BRB", "BLR", "BEL", "BLZ", "BEN", "BTN", "BOL", "BIH", "BWA", "BRA", "BRN", "BGR",
        "BFA", "BDI", "CPV", "KHM", "CMR", "CAN", "CAF", "TCD", "CHL", "CHN", "COL", "COM", "COG",
        "COD", "CRI", "CIV", "HRV", "CUB", "CYP", "CZE", "DNK", "DJI", "DMA", "DOM", "ECU", "EGY",
        "SLV", "GNQ", "ERI", "EST", "SWZ", "ETH", "FJI", "FIN", "FRA", "GAB", "GMB", "GEO", "DEU",
        "GHA", "GRC", "GRD", "GTM", "GIN", "GNB", "GUY", "HTI", "HND", "HUN", "ISL", "IND", "IDN",
        "IRN", "IRQ", "IRL", "ISR", "ITA", "JAM", "JPN", "JOR", "KAZ", "KEN", "KIR", "PRK", "KOR",
        "KWT", "KGZ", "LAO", "LVA", "LBN", "LSO", "LBR", "LBY", "LIE", "LTU", "LUX", "MDG", "MWI",
        "MYS", "MDV", "MLI", "MLT", "MHL", "MRT", "MUS", "MEX", "FSM", "MDA", "MCO", "MNG", "MNE",
        "MAR", "MOZ", "MMR", "NAM", "NRU", "NPL", "NLD", "NZL", "NIC", "NER", "NGA", "MKD", "NOR",
        "OMN", "PAK", "PLW", "PSE", "PAN", "PNG", "PRY", "PER", "PHL", "POL", "PRT", "QAT", "ROU",
        "RUS", "RWA", "KNA", "LCA", "VCT", "WSM", "SMR", "STP", "SAU", "SEN", "SRB", "SYC", "SLE",
        "SGP", "SVK", "SVN", "SLB", "SOM", "ZAF", "SSD", "ESP", "LKA", "SDN", "SUR", "SWE", "CHE",
        "SYR", "TWN", "TJK", "TZA", "THA", "TLS", "TGO", "TON", "TTO", "TUN", "TUR", "TKM", "TUV",
        "UGA", "UKR", "ARE", "GBR", "USA", "URY", "UZB", "VUT", "VAT", "VEN", "VNM", "YEM", "ZMB",
        "ZWE", "HKG", "MAC", "PRI", "REU", "GLP", "MTQ", "GUF", "MYT", "NCL", "PYF",
    }
)


def _norm_col_name(name: str) -> str:
    """Normalise un nom de colonne en ASCII minuscule pour les heuristiques."""
    nfkd = unicodedata.normalize("NFKD", name)
    ascii_str = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "_", ascii_str.lower()).strip("_")


def _tokens(norm_name: str) -> set[str]:
    return set(norm_name.split("_"))


def _match_ratio(values: list[str], pattern: re.Pattern[str]) -> float:
    if not values:
        return 0.0
    hits = sum(1 for v in values if pattern.match(v))
    return hits / len(values)


def detect_pivot(
    column_name: str,
    dtype: str,
    sample_values: list[str],
    distinct_count: int,
) -> tuple[PivotType | None, float, str]:
    """Détecte si une colonne correspond à une clé de pivot connue.

    Retourne (pivot_type, confidence [0..1], explication).
    """
    norm_name = _norm_col_name(column_name)
    toks = _tokens(norm_name)
    dtype_upper = dtype.upper()
    cleaned = [v.strip() for v in sample_values if v is not None and v.strip() != ""]

    # 1. Type natif DATE / TIMESTAMP dans DuckDB
    if any(t in dtype_upper for t in ("DATE", "TIMESTAMP")):
        return PivotType.DATE, 0.95, f"type DuckDB natif ({dtype})"

    if not cleaned:
        return None, 0.0, ""

    candidates: list[tuple[PivotType, float, str]] = []

    # 2. SIRET (14 chiffres)
    siret_ratio = _match_ratio(cleaned, RE_SIRET)
    if siret_ratio >= 0.80:
        hint = "siret" in norm_name
        conf = min(1.0, 0.85 + (0.15 if hint else 0.0))
        candidates.append((PivotType.SIRET, conf, f"{siret_ratio:.0%} format 14 chiffres" + (" + nom" if hint else "")))

    # 3. SIREN (9 chiffres)
    siren_ratio = _match_ratio(cleaned, RE_SIREN)
    is_phone = any(k in norm_name for k in ("tel", "phone", "fax", "mobile"))
    if siren_ratio >= 0.80 and not is_phone:
        hint = "siren" in norm_name
        conf = min(1.0, 0.70 + (0.25 if hint else 0.0))
        candidates.append((PivotType.SIREN, conf, f"{siren_ratio:.0%} format 9 chiffres" + (" + nom" if hint else "")))

    # 4. Code NAF / APE / NACE (ex: 62.01Z ou 6201Z)
    naf_ratio = _match_ratio(cleaned, RE_NAF)
    if naf_ratio >= 0.75:
        hint = any(k in norm_name for k in ("naf", "nace", "ape", "activite", "aprm", "apet", "apen"))
        conf = min(1.0, 0.85 + (0.15 if hint else 0.0))
        candidates.append((PivotType.CODE_NAF, conf, f"{naf_ratio:.0%} motif NAF/APE" + (" + nom" if hint else "")))

    # 5. Code INSEE commune (5 caractères, en excluant explicitement les codes postaux)
    insee_ratio = _match_ratio(cleaned, RE_INSEE)
    is_postal = any(k in norm_name for k in ("postal", "zip", "cedex")) or "cp" in toks
    insee_hint = any(k in norm_name for k in ("insee", "cog", "codgeo", "commune", "com"))
    if insee_ratio >= 0.80 and not is_postal:
        conf = min(1.0, (0.72 if not insee_hint else 0.92))
        if insee_hint or distinct_count >= 5:
            candidates.append(
                (PivotType.CODE_INSEE, conf, f"{insee_ratio:.0%} motif INSEE 5 car." + (" + nom" if insee_hint else ""))
            )

    # 6. Département français (01..95, 2A, 2B, 971..976) — exige un indice dans le nom pour éviter les faux positifs
    dept_hint = any(k in norm_name for k in ("departement", "dept", "dep", "dpt"))
    dept_ratio = _match_ratio(cleaned, RE_DEPT)
    if dept_ratio >= 0.85 and dept_hint and distinct_count <= 115:
        conf = 0.92 if distinct_count >= 2 else 0.75
        candidates.append((PivotType.DEPARTEMENT, conf, f"{dept_ratio:.0%} codes département + nom"))

    # 7. Pays ISO (alpha-2 / alpha-3, tolère quelques agrégats régionaux type EU27_2020 si nom explicite)
    upper_vals = [v.upper() for v in cleaned]
    iso2_ratio = sum(1 for v in upper_vals if v in ISO_ALPHA2) / len(upper_vals)
    iso3_ratio = sum(1 for v in upper_vals if v in ISO_ALPHA3 or v == "XKX") / len(upper_vals)
    iso_ratio = max(iso2_ratio, iso3_ratio)
    country_hint = any(k in norm_name for k in ("pays", "country", "iso", "nation", "geo", "zone"))
    min_iso_ratio = 0.70 if (country_hint and distinct_count >= 5) else 0.85
    if iso_ratio >= min_iso_ratio and (country_hint or (distinct_count >= 4 and iso3_ratio >= 0.85)):
        conf = min(1.0, 0.75 + (0.20 if country_hint else 0.0))
        kind = "ISO-3" if iso3_ratio >= iso2_ratio else "ISO-2"
        candidates.append((PivotType.COUNTRY_ISO, conf, f"{iso_ratio:.0%} codes pays {kind}" + (" + nom" if country_hint else "")))

    # 8. Année (4 chiffres 1800..2099)
    year_ratio = _match_ratio(cleaned, RE_YEAR)
    year_hint = (
        any(k in norm_name for k in ("annee", "year", "exercice", "millesime", "periode", "period", "date"))
        or "an" in toks
    )
    if year_ratio >= 0.90:
        if year_hint:
            candidates.append((PivotType.YEAR, 0.92, f"{year_ratio:.0%} années 4 chiffres + nom"))
        elif distinct_count <= 120:
            # Vérifie que les valeurs sont dans une plage plausible (1900..2035)
            nums = [int(v) for v in cleaned if RE_YEAR.match(v)]
            if nums and min(nums) >= 1900 and max(nums) <= 2035:
                candidates.append((PivotType.YEAR, 0.72, f"{year_ratio:.0%} années ({min(nums)}–{max(nums)})"))

    # 9. Date sous forme de chaîne (YYYY-MM-DD, DD/MM/YYYY, YYYY-MM)
    date_ratio = _match_ratio(cleaned, RE_DATE_STR)
    if date_ratio >= 0.85:
        date_hint = any(k in norm_name for k in ("date", "jour", "mois", "period", "creation", "immat", "debut", "fin"))
        conf = min(1.0, 0.80 + (0.15 if date_hint else 0.0))
        candidates.append((PivotType.DATE, conf, f"{date_ratio:.0%} chaînes date" + (" + nom" if date_hint else "")))

    if not candidates:
        return None, 0.0, ""

    best = max(candidates, key=lambda item: item[1])
    return best[0], round(best[1], 2), best[2]


def normalize_pivot_sql(column_name: str, pivot_type: PivotType) -> str:
    """Expression SQL DuckDB normalisant une colonne pivot avant comparaison/jointure."""
    qcol = '"' + column_name.replace('"', '""') + '"'
    base = f"UPPER(TRIM(CAST({qcol} AS VARCHAR)))"

    if pivot_type == PivotType.CODE_NAF:
        return f"REPLACE({base}, '.', '')"
    if pivot_type == PivotType.DEPARTEMENT:
        # Normalise '1' -> '01' tout en préservant '2A', '2B', '971'
        return f"CASE WHEN LENGTH({base}) = 1 THEN '0' || {base} ELSE {base} END"
    if pivot_type in (PivotType.SIREN, PivotType.SIRET, PivotType.CODE_INSEE):
        return f"REPLACE({base}, ' ', '')"
    if pivot_type == PivotType.COUNTRY_ISO:
        # Harmonise ISO-2 (Eurostat FR, DE, EL, UK...) et ISO-3 (World Bank FRA, DEU, GRC, GBR...) en ISO-3 canonique
        when_clauses = " ".join(f"WHEN '{k}' THEN '{v}'" for k, v in ISO2_TO_ISO3.items())
        return f"CASE {base} {when_clauses} ELSE {base} END"
    return base
