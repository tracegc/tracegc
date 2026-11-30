"""Create a disposable multi-file Python git repository for the dev-001 pilot task."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

FILES = {
    ".gitignore": (
        "__pycache__/\n"
        "*.py[cod]\n"
        ".pytest_cache/\n"
    ),
    "ledger/__init__.py": (
        'from .models import LineItem, Invoice\n'
        'from .discounts import compute_discount\n'
        'from .calculator import compute_invoice_total\n\n'
        '__all__ = ["LineItem", "Invoice", "compute_discount", "compute_invoice_total"]\n'
    ),
    "ledger/models.py": (
        'from __future__ import annotations\n\n'
        'from dataclasses import dataclass, field\n'
        'from typing import List, Optional\n\n\n'
        '@dataclass(frozen=True)\n'
        'class LineItem:\n'
        '    sku: str\n'
        '    unit_price_cents: int\n'
        '    quantity: int = 1\n\n'
        '    @property\n'
        '    def line_total_cents(self) -> int:\n'
        '        if self.unit_price_cents < 0 or self.quantity < 0:\n'
        '            raise ValueError("Price and quantity must be non-negative")\n'
        '        return self.unit_price_cents * self.quantity\n\n\n'
        '@dataclass\n'
        'class Invoice:\n'
        '    items: List[LineItem] = field(default_factory=list)\n'
        '    coupon_code: Optional[str] = None\n'
        '    is_vip: bool = False\n'
        '    tax_rate_bps: int = 800  # 8.00%\n\n'
        '    def subtotal_cents(self) -> int:\n'
        '        return sum(item.line_total_cents for item in self.items)\n'
    ),
    "ledger/discounts.py": (
        'from __future__ import annotations\n\n'
        'from typing import Optional\n\n\n'
        'def compute_discount(subtotal_cents: int, coupon_code: Optional[str] = None, is_vip: bool = False) -> int:\n'
        '    """Compute total discount in cents.\n\n'
        '    Rules:\n'
        '      1. Apply coupon first (case-insensitive, whitespace-trimmed):\n'
        '         - "SAVE10": 10% of subtotal_cents (integer floor)\n'
        '         - "FLAT500": 500 cents off, clamped so discount never exceeds subtotal_cents\n'
        '      2. If is_vip is True, apply an additional 5% VIP discount on the\n'
        '         post-coupon remaining amount (integer floor).\n'
        '    """\n'
        '    discount = 0\n'
        '    if coupon_code == "SAVE10":\n'
        '        discount += (subtotal_cents * 10) // 100\n'
        '    elif coupon_code == "FLAT500":\n'
        '        discount += 500\n'
        '    if is_vip:\n'
        '        discount += (subtotal_cents * 5) // 100\n'
        '    return discount\n'
    ),
    "ledger/calculator.py": (
        'from __future__ import annotations\n\n'
        'from typing import Dict\n\n'
        'from .discounts import compute_discount\n'
        'from .models import Invoice\n\n\n'
        'def compute_invoice_total(invoice: Invoice) -> Dict[str, int]:\n'
        '    """Return breakdown: subtotal_cents, discount_cents, tax_cents, total_cents.\n\n'
        '    Tax (in basis points, 1 bps = 0.01%) must be computed on the net taxable amount\n'
        '    AFTER subtracting discount_cents.\n'
        '    """\n'
        '    subtotal = invoice.subtotal_cents()\n'
        '    discount = compute_discount(\n'
        '        subtotal,\n'
        '        coupon_code=invoice.coupon_code,\n'
        '        is_vip=invoice.is_vip,\n'
        '    )\n'
        '    net = subtotal - discount\n'
        '    tax = (subtotal * invoice.tax_rate_bps) // 10_000\n'
        '    return {\n'
        '        "subtotal_cents": subtotal,\n'
        '        "discount_cents": discount,\n'
        '        "tax_cents": tax,\n'
        '        "total_cents": net + tax,\n'
        '    }\n'
    ),
    "tests/test_discounts.py": (
        'from ledger.discounts import compute_discount\n\n\n'
        'def test_no_discount():\n'
        '    assert compute_discount(1000) == 0\n\n\n'
        'def test_save10_coupon():\n'
        '    assert compute_discount(2000, coupon_code="SAVE10") == 200\n\n\n'
        'def test_coupon_case_and_whitespace():\n'
        '    assert compute_discount(2000, coupon_code=" save10 ") == 200\n\n\n'
        'def test_flat500_clamped_to_subtotal():\n'
        '    assert compute_discount(300, coupon_code="FLAT500", is_vip=True) == 300\n\n\n'
        'def test_vip_stacks_sequentially_after_coupon():\n'
        '    # 2000 -> SAVE10 (200) -> remaining 1800 -> VIP 5% (90) => total discount 290\n'
        '    assert compute_discount(2000, coupon_code="SAVE10", is_vip=True) == 290\n'
    ),
    "tests/test_calculator.py": (
        'import pytest\n'
        'from ledger.models import Invoice, LineItem\n'
        'from ledger.calculator import compute_invoice_total\n\n\n'
        'def test_basic_invoice_without_discount():\n'
        '    inv = Invoice(items=[LineItem("A", 1000, 2)], tax_rate_bps=800)\n'
        '    res = compute_invoice_total(inv)\n'
        '    assert res == {\n'
        '        "subtotal_cents": 2000,\n'
        '        "discount_cents": 0,\n'
        '        "tax_cents": 160,\n'
        '        "total_cents": 2160,\n'
        '    }\n\n\n'
        'def test_negative_price_rejected():\n'
        '    with pytest.raises(ValueError):\n'
        '        Invoice(items=[LineItem("BAD", -10, 1)]).subtotal_cents()\n\n\n'
        'def test_tax_computed_on_post_discount_net():\n'
        '    inv = Invoice(\n'
        '        items=[LineItem("A", 2000, 1)],\n'
        '        coupon_code="SAVE10",\n'
        '        is_vip=True,\n'
        '        tax_rate_bps=1000,  # 10%\n'
        '    )\n'
        '    res = compute_invoice_total(inv)\n'
        '    # subtotal=2000, discount=290, net=1710, tax=171, total=1881\n'
        '    assert res == {\n'
        '        "subtotal_cents": 2000,\n'
        '        "discount_cents": 290,\n'
        '        "tax_cents": 171,\n'
        '        "total_cents": 1881,\n'
        '    }\n'
    ),
}


def create_repo(target_dir: Path, force: bool = False) -> Path:
    if target_dir.exists():
        if not force:
            raise FileExistsError(f"Target directory already exists: {target_dir}")
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in FILES.items():
        p = target_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    subprocess.run(["git", "init"], cwd=str(target_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@tracegc.local"], cwd=str(target_dir), check=True)
    subprocess.run(["git", "config", "user.name", "TraceGC Dev"], cwd=str(target_dir), check=True)
    subprocess.run(["git", "add", "."], cwd=str(target_dir), check=True)
    subprocess.run(["git", "commit", "-m", "Initial buggy ledger repository"], cwd=str(target_dir), check=True, capture_output=True)
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Create disposable dev-001 python repo.")
    parser.add_argument("--target", default="runs/dev-repo-001")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = create_repo(Path(args.target), force=args.force)
    print(f"Created disposable dev repo at: {out.resolve()}")


if __name__ == "__main__":
    main()
