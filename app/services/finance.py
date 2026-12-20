"""Mortgage arithmetic.

Deliberately not a model's job. An EMI quoted by a language model is a made-up
number that a buyer may act on; these are closed-form formulas the assistant
calls as a tool so every figure it reports is computed, not generated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class LoanQuote:
    property_price: float
    down_payment: float
    loan_amount: float
    annual_rate_percent: float
    tenure_years: int
    monthly_emi: float
    total_payable: float
    total_interest: float
    # Lenders in India typically cap the EMI at ~50% of net monthly income.
    required_monthly_income: float
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "property_price": round(self.property_price, 2),
            "down_payment": round(self.down_payment, 2),
            "loan_amount": round(self.loan_amount, 2),
            "annual_rate_percent": self.annual_rate_percent,
            "tenure_years": self.tenure_years,
            "monthly_emi": round(self.monthly_emi, 2),
            "total_payable": round(self.total_payable, 2),
            "total_interest": round(self.total_interest, 2),
            "required_monthly_income": round(self.required_monthly_income, 2),
            "notes": self.notes,
        }


def calculate_emi(
    *,
    property_price: float,
    annual_rate_percent: float = 8.5,
    tenure_years: int = 20,
    down_payment_percent: float = 20.0,
    down_payment_amount: float | None = None,
) -> LoanQuote:
    """Equated monthly instalment on a reducing-balance loan.

    ``EMI = P · r · (1+r)^n / ((1+r)^n - 1)`` where *r* is the monthly rate and
    *n* the number of instalments. A zero rate degenerates to simple division,
    which the general formula cannot express.
    """
    if property_price <= 0:
        raise ValueError("property_price must be positive")
    if tenure_years <= 0:
        raise ValueError("tenure_years must be positive")
    if annual_rate_percent < 0:
        raise ValueError("annual_rate_percent cannot be negative")

    notes: list[str] = []

    if down_payment_amount is not None:
        down_payment = min(max(down_payment_amount, 0.0), property_price)
        if down_payment != down_payment_amount:
            notes.append("The down payment was clamped to the property price.")
    else:
        down_payment = property_price * (min(max(down_payment_percent, 0.0), 100.0) / 100.0)

    loan_amount = property_price - down_payment
    months = tenure_years * 12

    if loan_amount <= 0:
        return LoanQuote(
            property_price=property_price,
            down_payment=down_payment,
            loan_amount=0.0,
            annual_rate_percent=annual_rate_percent,
            tenure_years=tenure_years,
            monthly_emi=0.0,
            total_payable=property_price,
            total_interest=0.0,
            required_monthly_income=0.0,
            notes=[*notes, "The purchase is fully funded; no loan is required."],
        )

    monthly_rate = annual_rate_percent / 12 / 100
    if monthly_rate == 0:
        emi = loan_amount / months
    else:
        growth = (1 + monthly_rate) ** months
        emi = loan_amount * monthly_rate * growth / (growth - 1)

    total_payable = emi * months
    if down_payment < property_price * 0.10:
        notes.append(
            "Most Indian lenders fund at most 80-90% of value, so this down "
            "payment may be below their minimum."
        )

    return LoanQuote(
        property_price=property_price,
        down_payment=down_payment,
        loan_amount=loan_amount,
        annual_rate_percent=annual_rate_percent,
        tenure_years=tenure_years,
        monthly_emi=emi,
        total_payable=total_payable,
        total_interest=total_payable - loan_amount,
        required_monthly_income=emi * 2,
        notes=notes,
    )


def affordable_price(
    *,
    monthly_income: float,
    annual_rate_percent: float = 8.5,
    tenure_years: int = 20,
    down_payment_available: float = 0.0,
    emi_to_income_ratio: float = 0.5,
) -> dict[str, Any]:
    """Invert the EMI formula: the price supported by a given income."""
    if monthly_income <= 0:
        raise ValueError("monthly_income must be positive")

    affordable_emi = monthly_income * emi_to_income_ratio
    months = tenure_years * 12
    monthly_rate = annual_rate_percent / 12 / 100

    if monthly_rate == 0:
        loan_amount = affordable_emi * months
    else:
        growth = (1 + monthly_rate) ** months
        loan_amount = affordable_emi * (growth - 1) / (monthly_rate * growth)

    return {
        "affordable_emi": round(affordable_emi, 2),
        "loan_amount": round(loan_amount, 2),
        "down_payment_available": round(down_payment_available, 2),
        "indicative_budget": round(loan_amount + down_payment_available, 2),
    }


def format_inr(amount: float) -> str:
    """Render rupees the way Indian listings do: crore and lakh."""
    if amount >= 10_000_000:
        value = amount / 10_000_000
        return f"₹{value:.2f} crore".replace(".00 ", " ")
    if amount >= 100_000:
        value = amount / 100_000
        return f"₹{value:.2f} lakh".replace(".00 ", " ")
    return f"₹{amount:,.0f}"
