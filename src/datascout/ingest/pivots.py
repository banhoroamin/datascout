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

# Codes ISO 3166-1 alpha-2 et alpha-3 courants (couverture complète des pays)
ISO_ALPHA2: frozenset[str] = frozenset(
    {
        "AF", "AL", "DZ", "AD", "AO", "AG", "AR", "AM", "AU", "AT", "AZ", "BS", "BH", "BD", "BB",
        "BY", "BE", "BZ", "BJ", "BT", "BO", "BA", "BW", "BR", "BN", "BG", "BF", "BI", "CV", "KH",
        "CM", "CA", "CF", "TD", "CL", "CN", "CO", "KM", "CG", "CD", "CR", "CI", "HR", "CU", "CY",
        "CZ", "DK", "DJ", "DM", "DO", "EC", "EG", "SV", "GQ", "ER", "EE", "SZ", "ET", "FJ", "FI",
        "FR", "GA", "GM", "GE", "DE", "GH", "GR", "GD", "GT", "GN", "GW", "GY", "HT", "HN", "HU",
        "IS", "IN", "ID", "IR", "IQ", "IE", "IL", "IT", "JM", "JP", "JO", "KZ", "KE", "KI", "KP",
        "KR", "KW", "KG", "LA", "LV", "LB", "LS", "LR", "LY", "LI", "LT", "LU", "MG", "MW", "MY",
        "MV", "ML", "MT", "MH", "MR", "MU", "MX", "FM", "MD", "MC", "MN", "ME", "MA", "MZ", "MM",
        "NA", "NR", "NP", "NL", "NZ", "NI", "NE", "NG", "MK", "NO", "OM", "PK", "PW", "PS", "PA",
        "PG", "PY", "PE", "PH", "PL", "PT", "QA", "RO", "RU", "RW", "KN", "LC", "VC", "WS", "SM",
        "ST", "SA", "SN", "RS", "SC", "SL", "SG", "SK", "SI", "SB", "SO", "ZA", "SS", "ES", "LK",
        "SD", "SR", "SE", "CH", "SY", "TW", "TJ", "TZ", "TH", "TL", "TG", "TO", "TT", "TN", "TR",
        "TM", "TV", "UG", "UA", "AE", "GB", "UK", "US", "UY", "UZ", "VU", "VA", "VE", "VN", "YE",
        "ZM", "ZW", "EU", "HK", "MO", "PR", "RE", "GP", "MQ", "GF", "YT", "NC", "PF",
    }
)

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

    # 4. Code NAF / APE (ex: 62.01Z ou 6201Z)
    naf_ratio = _match_ratio(cleaned, RE_NAF)
    if naf_ratio >= 0.75:
        hint = any(k in norm_name for k in ("naf", "ape", "activite", "aprm", "apet", "apen"))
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

    # 7. Pays ISO (alpha-2 / alpha-3)
    upper_vals = [v.upper() for v in cleaned]
    iso2_ratio = sum(1 for v in upper_vals if v in ISO_ALPHA2) / len(upper_vals)
    iso3_ratio = sum(1 for v in upper_vals if v in ISO_ALPHA3) / len(upper_vals)
    iso_ratio = max(iso2_ratio, iso3_ratio)
    country_hint = any(k in norm_name for k in ("pays", "country", "iso", "nation", "geo", "zone"))
    if iso_ratio >= 0.85 and (country_hint or (distinct_count >= 4 and iso3_ratio >= 0.85)):
        conf = min(1.0, 0.75 + (0.20 if country_hint else 0.0))
        kind = "ISO-3" if iso3_ratio >= iso2_ratio else "ISO-2"
        candidates.append((PivotType.COUNTRY_ISO, conf, f"{iso_ratio:.0%} codes pays {kind}" + (" + nom" if country_hint else "")))

    # 8. Année (4 chiffres 1800..2099)
    year_ratio = _match_ratio(cleaned, RE_YEAR)
    year_hint = any(k in norm_name for k in ("annee", "year", "exercice", "millesime", "periode", "date")) or "an" in toks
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
    return base
