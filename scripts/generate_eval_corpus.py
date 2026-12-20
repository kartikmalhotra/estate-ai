"""Generate a labelled corpus of synthetic Indian property documents.

Extraction accuracy cannot be claimed without ground truth, and real deeds
cannot be committed to a repository — they are private documents containing
named individuals. So the corpus is synthesised: every document is rendered
from known field values, which become the labels.

Three things are deliberately varied, because they are what breaks extraction
in practice:

* **Rendering** — some documents keep a PDF text layer, others are rasterised
  to a noisy, slightly rotated image so the real OCR path is exercised.
* **Phrasing** — clause wording, date formats and party counts differ between
  templates, so the model cannot pattern-match one layout.
* **Defects** — a known share of documents carry a planted fault (words
  disagreeing with figures, a missing registration number, an expired RERA
  validity), with the expected red-flag code recorded in the label.

    python scripts/generate_eval_corpus.py --count 50
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from app.models.enums import DocumentKind

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "app" / "evals" / "corpus"

FIRST_NAMES = [
    "Ramesh",
    "Sunita",
    "Imran",
    "Priya",
    "Arjun",
    "Fatima",
    "Vikram",
    "Anjali",
    "Suresh",
    "Kavita",
    "Rahul",
    "Meera",
    "Sanjay",
    "Deepa",
    "Nikhil",
    "Asha",
]
SURNAMES = [
    "Kulkarni",
    "Deshpande",
    "Shaikh",
    "Menon",
    "Patil",
    "Khan",
    "Verma",
    "Rao",
    "Joshi",
    "Nair",
    "Gupta",
    "Iyer",
    "Sharma",
    "Reddy",
    "Bose",
    "Chatterjee",
]
CITIES = [
    ("Pune", "Maharashtra", "Haveli", "411045"),
    ("Mumbai", "Maharashtra", "Andheri", "400053"),
    ("Noida", "Uttar Pradesh", "Gautam Buddha Nagar", "201301"),
    ("Bengaluru", "Karnataka", "Bangalore South", "560076"),
    ("Hyderabad", "Telangana", "Serilingampally", "500081"),
]
LOCALITIES = ["Baner", "Wakad", "Kothrud", "Sector 76", "Whitefield", "Gachibowli", "Andheri West"]

# Which defect to plant, and the red-flag code it must produce.
DEFECTS: dict[str, str] = {
    "words_figures_mismatch": "consideration_words_figures_mismatch",
    "missing_registration": "missing_registration_number",
    "registration_before_execution": "registration_before_execution",
    "party_on_both_sides": "party_on_both_sides",
    "carpet_exceeds_built_up": "carpet_exceeds_built_up",
    "encumbrance": "encumbrance_disclosed",
    "rera_expired": "rera_registration_expired",
    "rera_malformed": "rera_number_malformed",
    "lease_unregistered": "long_lease_unregistered",
    "lease_dates_reversed": "lease_ends_before_it_starts",
}

UNITS = [(10_000_000, "Crore"), (100_000, "Lakh"), (1_000, "Thousand"), (100, "Hundred")]
ONES = [
    "",
    "One",
    "Two",
    "Three",
    "Four",
    "Five",
    "Six",
    "Seven",
    "Eight",
    "Nine",
    "Ten",
    "Eleven",
    "Twelve",
    "Thirteen",
    "Fourteen",
    "Fifteen",
    "Sixteen",
    "Seventeen",
    "Eighteen",
    "Nineteen",
]
TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def number_to_words(amount: int) -> str:
    """Render an integer in Indian numbering words, as a deed would."""

    def under_hundred(value: int) -> str:
        if value < 20:
            return ONES[value]
        tens, ones = divmod(value, 10)
        return (TENS[tens] + (" " + ONES[ones] if ones else "")).strip()

    parts: list[str] = []
    remaining = amount
    for multiplier, name in UNITS:
        count, remaining = divmod(remaining, multiplier)
        if count:
            parts.append(f"{under_hundred(count)} {name}")
    if remaining:
        parts.append(under_hundred(remaining))
    return " ".join(parts) if parts else "Zero"


def _person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(SURNAMES)}"


def _format_date(value: dt.date, style: str) -> str:
    """Indian documents are inconsistent; the extractor must cope with all three."""
    if style == "dmy_slash":
        return value.strftime("%d/%m/%Y")
    if style == "dmy_long":
        return value.strftime("%d day of %B, %Y").lstrip("0")
    return value.strftime("%d-%m-%Y")


def _rera_number(rng: random.Random, state: str, malformed: bool) -> str:
    if malformed:
        return rng.choice(["P5210ABC", "RERA-UNKNOWN-9", "N/A-00"])
    if state == "Maharashtra":
        return f"P{rng.randint(10**10, 10**11 - 1)}"
    if state == "Uttar Pradesh":
        return f"UPRERAPRJ{rng.randint(100000, 999999)}"
    if state == "Karnataka":
        return f"PRM/KA/RERA/1251/446/PR/{rng.randint(100000, 999999)}/000{rng.randint(100, 999)}"
    if state == "Telangana":
        return f"TS/{rng.randint(1, 99)}/{rng.randint(1, 12)}/{rng.randint(2020, 2026)}"
    return f"P{rng.randint(10**10, 10**11 - 1)}"


# --- Document builders -----------------------------------------------------


def build_sale_deed(rng: random.Random, defect: str | None) -> tuple[list[str], dict[str, Any]]:
    city, state, taluka, pincode = rng.choice(CITIES)
    locality = rng.choice(LOCALITIES)
    date_style = rng.choice(["dmy_slash", "dmy_long", "dmy_dash"])

    sellers = [_person(rng) for _ in range(rng.choice([1, 1, 2]))]
    buyers = [_person(rng) for _ in range(rng.choice([1, 1, 2]))]
    if defect == "party_on_both_sides":
        buyers = [sellers[0], *buyers[1:]] if len(buyers) > 1 else [sellers[0]]

    consideration = rng.randrange(4_000_000, 60_000_000, 50_000)
    words_amount = consideration
    if defect == "words_figures_mismatch":
        words_amount = consideration + rng.randrange(500_000, 5_000_000, 50_000)

    execution = dt.date(rng.randint(2021, 2025), rng.randint(1, 12), rng.randint(1, 28))
    registration = execution + dt.timedelta(days=rng.randint(1, 30))
    if defect == "registration_before_execution":
        registration = execution - dt.timedelta(days=rng.randint(5, 40))

    built_up = float(rng.randrange(600, 3200, 10))
    carpet = round(built_up * rng.uniform(0.70, 0.85))
    if defect == "carpet_exceeds_built_up":
        carpet = round(built_up * rng.uniform(1.08, 1.3))
    plot = float(rng.randrange(900, 4000, 10))

    survey = f"{rng.randint(10, 320)}/{rng.randint(1, 20)}"
    witnesses = [_person(rng) for _ in range(2)]
    registration_number = (
        None
        if defect == "missing_registration"
        else f"{city[:3].upper()}-{rng.randint(1, 9)}-{rng.randint(1000, 9999)}-{registration.year}"
    )
    stamp_duty = round(consideration * 0.06)
    registration_fee = min(round(consideration * 0.01), 30_000)
    sub_registrar = f"Sub-Registrar, {taluka}"

    encumbrance_text = ""
    if defect == "encumbrance":
        bank = rng.choice(["State Bank of India", "HDFC Bank", "Bank of Maharashtra"])
        encumbrance_text = (
            f"AND WHEREAS the Schedule Property stands mortgaged to {bank} under a "
            f"deed of simple mortgage, and the said charge is subsisting as on the "
            f"date of these presents."
        )

    paragraphs = [
        "<b>DEED OF ABSOLUTE SALE</b>",
        (
            f"This Deed of Sale is made and executed on this "
            f"{_format_date(execution, date_style)} at {city}, {state}."
        ),
        (
            "<b>BETWEEN</b><br/>"
            + "<br/>".join(
                f"{i + 1}. Shri/Smt. {name}, aged about {rng.randint(28, 68)} years, "
                f"residing at {rng.randint(1, 400)}, {rng.choice(LOCALITIES)}, {city} "
                f'- {pincode}, hereinafter called the "VENDOR".'
                for i, name in enumerate(sellers)
            )
        ),
        (
            "<b>AND</b><br/>"
            + "<br/>".join(
                f"{i + 1}. Shri/Smt. {name}, aged about {rng.randint(26, 60)} years, "
                f"residing at {rng.randint(1, 400)}, {rng.choice(LOCALITIES)}, {city} "
                f'- {pincode}, hereinafter called the "PURCHASER".'
                for i, name in enumerate(buyers)
            )
        ),
        (
            f"WHEREAS the Vendor is the absolute and lawful owner of the property "
            f"more particularly described in the Schedule hereunder written, bearing "
            f"Survey No. {survey}, situated at {locality}, {city}, Taluka {taluka}, "
            f"{state}, admeasuring {plot:.0f} square feet of land with a built-up "
            f"area of {built_up:.0f} square feet and carpet area of {carpet:.0f} "
            f"square feet."
        ),
    ]
    if encumbrance_text:
        paragraphs.append(encumbrance_text)

    paragraphs += [
        (
            f"NOW THIS DEED WITNESSETH that in consideration of a sum of "
            f"Rs. {consideration:,}/- (Rupees {number_to_words(words_amount)} Only) "
            f"paid by the Purchaser to the Vendor, the receipt whereof the Vendor "
            f"hereby admits and acknowledges, the Vendor doth hereby grant, convey "
            f"and transfer unto the Purchaser the Schedule Property."
        ),
        (
            f"Stamp duty of Rs. {stamp_duty:,}/- and registration fee of "
            f"Rs. {registration_fee:,}/- have been paid as required under the "
            f"Maharashtra Stamp Act."
        ),
        (
            "The Vendor has this day delivered vacant and peaceful possession of the "
            "Schedule Property to the Purchaser."
        ),
        (
            f"<b>SCHEDULE OF PROPERTY</b><br/>All that piece and parcel of property "
            f"bearing Survey No. {survey}, {locality}, {city} - {pincode}, "
            f"{state}, bounded as follows: East by access road, West by Survey No. "
            f"{rng.randint(10, 320)}, North by open plot, South by adjoining building."
        ),
    ]
    if registration_number:
        paragraphs.append(
            f"Registered at the office of the {sub_registrar} on "
            f"{_format_date(registration, date_style)} as Document No. "
            f"{registration_number}."
        )
    else:
        paragraphs.append(
            "The parties shall present this instrument for registration in due course."
        )

    paragraphs.append(
        "<b>WITNESSES</b><br/>" + "<br/>".join(f"{i + 1}. {w}" for i, w in enumerate(witnesses))
    )

    # Every field the rendered document actually states must be labelled.
    # Omitting one makes a correct extraction score as a fabrication, which
    # is how the first run of this corpus reported a 16% fabrication rate
    # that was entirely the labels' fault.
    labels = {
        "execution_date": execution.isoformat(),
        "registration_date": registration.isoformat() if registration_number else None,
        "registration_number": registration_number,
        "sub_registrar_office": sub_registrar if registration_number else None,
        "seller_names": sellers,
        "buyer_names": buyers,
        "consideration_amount": float(consideration),
        "consideration_in_words": f"Rupees {number_to_words(words_amount)} Only",
        "stamp_duty_paid": float(stamp_duty),
        "registration_fee": float(registration_fee),
        "market_value": None,
        "property_address": f"Survey No. {survey}, {locality}, {city} - {pincode}, {state}",
        "plot_area_sqft": plot,
        "built_up_area_sqft": built_up,
        "carpet_area_sqft": float(carpet),
        "survey_number": survey,
        "possession_handed_over": True,
        # None, not False: a document with no encumbrance clause is silent on
        # the question, and the extractor is told to return null when silent.
        "encumbrances_mentioned": True if defect == "encumbrance" else None,
        "encumbrance_details": encumbrance_text or None,
        "witness_names": witnesses,
    }
    return paragraphs, labels


def build_lease(rng: random.Random, defect: str | None) -> tuple[list[str], dict[str, Any]]:
    city, state, taluka, pincode = rng.choice(CITIES)
    locality = rng.choice(LOCALITIES)
    date_style = rng.choice(["dmy_slash", "dmy_dash"])

    lessors = [_person(rng)]
    lessees = [_person(rng)]
    if defect == "party_on_both_sides":
        lessees = [lessors[0]]

    rent = rng.randrange(12_000, 150_000, 500)
    deposit = rent * rng.choice([2, 3, 6, 10])
    maintenance = rng.choice([0, 1_500, 2_500, 4_000])
    tenure = rng.choice([11, 12, 24, 36, 60])
    start = dt.date(rng.randint(2023, 2026), rng.randint(1, 12), 1)
    end = start + dt.timedelta(days=int(tenure * 30.44))
    if defect == "lease_dates_reversed":
        start, end = end, start
    agreement_date = min(start, end) - dt.timedelta(days=rng.randint(1, 20))

    # A lease of 12 months or more that is unregistered trips the
    # long_lease_unregistered rule, so a document without that planted defect
    # must be registered — otherwise the corpus labels a genuinely defective
    # document as clean and the rule is scored as a false alarm.
    registered = True if tenure >= 12 else rng.choice([True, False])
    if defect == "lease_unregistered":
        tenure = rng.choice([24, 36])
        end = start + dt.timedelta(days=int(tenure * 30.44))
        registered = False

    escalation = rng.choice([0.0, 5.0, 7.0, 10.0])
    lock_in = rng.choice([0, 6, 11, 12])
    notice = rng.choice([1, 2, 3])
    use = rng.choice(["residential purposes only", "commercial office use"])

    paragraphs = [
        "<b>LEAVE AND LICENCE / LEASE AGREEMENT</b>",
        f"Executed on {_format_date(agreement_date, date_style)} at {city}, {state}.",
        (
            f"<b>BETWEEN</b><br/>Shri/Smt. {lessors[0]}, residing at "
            f"{rng.randint(1, 400)}, {rng.choice(LOCALITIES)}, {city} - {pincode}, "
            f'hereinafter referred to as the "LESSOR".'
        ),
        (f'<b>AND</b><br/>Shri/Smt. {lessees[0]}, hereinafter referred to as the "LESSEE".'),
        (
            f"The Lessor hereby grants unto the Lessee the premises situated at "
            f"{locality}, {city}, Taluka {taluka} - {pincode}, for a term of "
            f"{tenure} months commencing from {_format_date(start, date_style)} and "
            f"expiring on {_format_date(end, date_style)}."
        ),
        (
            f"The Lessee shall pay a monthly rent of Rs. {rent:,}/- "
            f"(Rupees {number_to_words(rent)} Only) payable in advance on or before "
            f"the fifth day of each English calendar month."
        ),
        (
            f"The Lessee has paid an interest-free refundable security deposit of "
            f"Rs. {deposit:,}/- (Rupees {number_to_words(deposit)} Only), refundable "
            f"on expiry or earlier determination of this agreement."
        ),
        (
            f"The premises shall be used for {use}. "
            + (
                f"Monthly maintenance of Rs. {maintenance:,}/- shall be borne by the Lessee. "
                if maintenance
                else ""
            )
            + (
                f"The rent shall stand escalated by {escalation:.0f}% every 12 months. "
                if escalation
                else ""
            )
        ),
        (
            f"A lock-in period of {lock_in} months shall apply. Either party may "
            f"terminate this agreement by giving {notice} month(s) written notice."
        ),
        (
            "This agreement is duly registered before the Sub-Registrar of Assurances."
            if registered
            else "The parties have chosen not to register this agreement."
        ),
    ]

    labels = {
        "agreement_date": agreement_date.isoformat(),
        "lease_start_date": start.isoformat(),
        "lease_end_date": end.isoformat(),
        "tenure_months": tenure,
        "lessor_names": lessors,
        "lessee_names": lessees,
        "monthly_rent": float(rent),
        "security_deposit": float(deposit),
        "maintenance_charges": float(maintenance) if maintenance else None,
        "rent_escalation_percent": escalation or None,
        "escalation_frequency_months": 12 if escalation else None,
        "lock_in_months": lock_in,
        "notice_period_months": notice,
        "property_address": f"{locality}, {city}, Taluka {taluka} - {pincode}",
        "permitted_use": use,
        "is_registered": registered,
        "registration_number": None,
    }
    return paragraphs, labels


def build_rera(rng: random.Random, defect: str | None) -> tuple[list[str], dict[str, Any]]:
    city, state, taluka, pincode = rng.choice(CITIES)
    project = (
        f"{rng.choice(['Green', 'Silver', 'Royal', 'Orchid', 'Sunrise', 'Vistara'])} "
        f"{rng.choice(['Heights', 'Residency', 'Enclave', 'Park', 'Gardens', 'Towers'])}"
    )
    suffix = rng.choice(["Developers", "Infra", "Realty", "Builders"])
    promoter = f"{rng.choice(SURNAMES)} {suffix} Pvt. Ltd."
    number = _rera_number(rng, state, defect == "rera_malformed")
    project_locality = rng.choice(LOCALITIES)

    registration_date = dt.date(rng.randint(2020, 2024), rng.randint(1, 12), rng.randint(1, 28))
    validity = registration_date + dt.timedelta(days=365 * rng.randint(3, 6))
    if defect == "rera_expired":
        validity = dt.date.today() - dt.timedelta(days=rng.randint(30, 900))
    completion = validity - dt.timedelta(days=rng.randint(0, 180))

    units = rng.randint(40, 600)
    buildings = rng.randint(1, 9)
    area_sqm = float(rng.randrange(3000, 60000, 100))
    authority = {
        "Maharashtra": "Maharashtra Real Estate Regulatory Authority (MahaRERA)",
        "Uttar Pradesh": "Uttar Pradesh Real Estate Regulatory Authority",
        "Karnataka": "Karnataka Real Estate Regulatory Authority",
        "Telangana": "Telangana State Real Estate Regulatory Authority",
    }.get(state, "State Real Estate Regulatory Authority")

    paragraphs = [
        f"<b>{authority.upper()}</b>",
        "<b>REGISTRATION CERTIFICATE OF PROJECT</b>",
        "<b>FORM 'C'</b> [See rule 6(a)]",
        (
            f"This registration is granted under section 5 of the Real Estate "
            f"(Regulation and Development) Act, 2016 to the project "
            f"<b>{project}</b> bearing registration number <b>{number}</b>."
        ),
        (
            f"Promoter: {promoter}, having its registered office at "
            f"{rng.randint(1, 400)}, {rng.choice(LOCALITIES)}, {city} - {pincode}, {state}."
        ),
        (
            f"Project location: {project_locality}, {city}, Taluka {taluka}, "
            f"{state} - {pincode}. Total project area {area_sqm:.0f} square metres, "
            f"comprising {buildings} building(s) and {units} apartments."
        ),
        (
            f"Date of registration: {registration_date.strftime('%d/%m/%Y')}. "
            f"This registration is valid up to {validity.strftime('%d/%m/%Y')} unless "
            f"extended or revoked under the Act."
        ),
        (
            f"The promoter has declared the proposed date of completion as "
            f"{completion.strftime('%d/%m/%Y')}."
        ),
        (
            "The promoter shall comply with the provisions of the Act and the rules "
            "and regulations made thereunder. Failure to do so shall attract the "
            "penalties prescribed under the Act."
        ),
    ]

    labels = {
        "rera_registration_number": number,
        "project_name": project,
        "promoter_name": promoter,
        "state_authority": authority,
        "registration_date": registration_date.isoformat(),
        "validity_end_date": validity.isoformat(),
        "proposed_completion_date": completion.isoformat(),
        "total_area_sqm": area_sqm,
        "number_of_units": units,
        "number_of_buildings": buildings,
        "project_address": (f"{project_locality}, {city}, Taluka {taluka}, {state} - {pincode}"),
    }
    return paragraphs, labels


BUILDERS = {
    DocumentKind.SALE_DEED: build_sale_deed,
    DocumentKind.LEASE_AGREEMENT: build_lease,
    DocumentKind.RERA_CERTIFICATE: build_rera,
}

DEFECTS_BY_KIND: dict[DocumentKind, list[str]] = {
    DocumentKind.SALE_DEED: [
        "words_figures_mismatch",
        "missing_registration",
        "registration_before_execution",
        "party_on_both_sides",
        "carpet_exceeds_built_up",
        "encumbrance",
    ],
    DocumentKind.LEASE_AGREEMENT: ["lease_unregistered", "lease_dates_reversed"],
    DocumentKind.RERA_CERTIFICATE: ["rera_expired", "rera_malformed"],
}


def render_pdf(paragraphs: list[str], path: Path) -> None:
    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "body",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=10.5,
        leading=15,
        spaceAfter=7,
        alignment=4,
    )
    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=22 * mm,
        rightMargin=22 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title=path.stem,
    )
    flow: list[Any] = []
    for text in paragraphs:
        flow.append(Paragraph(text, body))
        flow.append(Spacer(1, 3))
    doc.build(flow)


def rasterise(pdf_path: Path, out_path: Path, rng: random.Random) -> None:
    """Flatten a PDF into a noisy image, so the OCR path is genuinely tested.

    A clean render would make OCR look better than it is in production, where
    documents arrive as phone photographs of registry printouts.
    """
    import pypdfium2 as pdfium
    from PIL import ImageDraw, ImageEnhance, ImageFilter

    document = pdfium.PdfDocument(str(pdf_path))
    try:
        frames = []
        for index in range(len(document)):
            image = document[index].render(scale=200 / 72).to_pil().convert("L")
            image = image.rotate(rng.uniform(-0.8, 0.8), expand=False, fillcolor=255)
            image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.85, 1.1))
            image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.6)))
            # Speckle, like a dusty scanner platen.
            draw = ImageDraw.Draw(image)
            for _ in range(int(image.width * image.height * 0.00012)):
                x = rng.randrange(image.width)
                y = rng.randrange(image.height)
                draw.point((x, y), fill=rng.randrange(0, 90))
            frames.append(image)
    finally:
        document.close()

    if len(frames) == 1:
        frames[0].save(out_path, format="PNG", optimize=True)
    else:
        # Multi-page scans are kept as a single TIFF, as a scanner would.
        frames[0].save(out_path, format="TIFF", save_all=True, append_images=frames[1:])


def generate(count: int, seed: int, scanned_share: float, defect_share: float) -> None:
    rng = random.Random(seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for stale in OUTPUT_DIR.iterdir():
        if stale.is_file():
            stale.unlink()

    # Weighted towards sale deeds, which is what a brokerage mostly handles.
    kinds = (
        [DocumentKind.SALE_DEED] * 5
        + [DocumentKind.LEASE_AGREEMENT] * 3
        + [DocumentKind.RERA_CERTIFICATE] * 2
    )

    manifest: list[dict[str, Any]] = []
    for index in range(1, count + 1):
        kind = kinds[(index - 1) % len(kinds)]
        defect = rng.choice(DEFECTS_BY_KIND[kind]) if rng.random() < defect_share else None
        paragraphs, labels = BUILDERS[kind](rng, defect)

        stem = f"{index:03d}-{kind.value}"
        pdf_path = OUTPUT_DIR / f"{stem}.pdf"
        render_pdf(paragraphs, pdf_path)

        scanned = rng.random() < scanned_share
        if scanned:
            image_path = OUTPUT_DIR / f"{stem}.png"
            rasterise(pdf_path, image_path, rng)
            pdf_path.unlink()
            file_name, content_type = image_path.name, "image/png"
        else:
            file_name, content_type = pdf_path.name, "application/pdf"

        manifest.append(
            {
                "id": stem,
                "file": file_name,
                "content_type": content_type,
                "document_kind": kind.value,
                "rendering": "scanned_image" if scanned else "text_pdf",
                "planted_defect": defect,
                "expected_red_flag": DEFECTS.get(defect) if defect else None,
                "labels": labels,
            }
        )

    manifest_path = OUTPUT_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "generated_at": dt.datetime.now(dt.UTC).isoformat(),
                "seed": seed,
                "count": len(manifest),
                "documents": manifest,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    scanned_count = sum(1 for d in manifest if d["rendering"] == "scanned_image")
    defect_count = sum(1 for d in manifest if d["planted_defect"])
    print(f"Wrote {len(manifest)} documents to {OUTPUT_DIR}")
    print(f"  text PDFs      : {len(manifest) - scanned_count}")
    print(f"  scanned images : {scanned_count}")
    print(f"  with a defect  : {defect_count}")
    for kind in BUILDERS:
        n = sum(1 for d in manifest if d["document_kind"] == kind.value)
        print(f"  {kind.value:20s}: {n}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--scanned-share", type=float, default=0.4)
    parser.add_argument("--defect-share", type=float, default=0.45)
    args = parser.parse_args()
    generate(args.count, args.seed, args.scanned_share, args.defect_share)


if __name__ == "__main__":
    main()
