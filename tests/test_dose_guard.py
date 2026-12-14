"""
Tests for Dose Guard (models/rag/dose_guard.py)
"""
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.rag.dose_guard import extract_doses, verify, apply


def test_case_a():
    # (a) answer 'Fipronil 80% WG: 50-62.5 kg' with passage 'Fipronil 80% WG 50 - 62.5 g' must be flagged
    ans = "Fipronil 80% WG: 50-62.5 kg"
    pas = ["Fipronil 80% WG 50 - 62.5 g"]
    unverified = verify(ans, pas)
    # '50-62.5kg' should be in unverified doses
    assert "50-62.5kg" in unverified, f"Expected '50-62.5kg' in unverified, got {unverified}"
    return True


def test_case_b():
    # (b) 'Mancozeb @ 2 g/l' with passage 'mancozeb @ 2 g / l' must pass
    ans = "Mancozeb @ 2 g/l"
    pas = ["mancozeb @ 2 g / l"]
    unverified = verify(ans, pas)
    assert len(unverified) == 0, f"Expected no unverified doses, got {unverified}"
    return True


def test_case_c():
    # (c) '1000 ml/ha' with passage '1000 ml' must pass
    ans = "1000 ml/ha"
    pas = ["1000 ml"]
    unverified = verify(ans, pas)
    assert len(unverified) == 0, f"Expected no unverified doses, got {unverified}"
    return True


def test_case_d():
    # (d) '150-250 g' with passage '150 - 250 g' must pass
    ans = "150-250 g"
    pas = ["150 - 250 g"]
    unverified = verify(ans, pas)
    assert len(unverified) == 0, f"Expected no unverified doses, got {unverified}"
    return True


if __name__ == "__main__":
    tests = [
        ("Test (a) Fipronil kg vs g flagged", test_case_a),
        ("Test (b) Mancozeb 2 g/l pass", test_case_b),
        ("Test (c) 1000 ml/ha vs 1000 ml pass", test_case_c),
        ("Test (d) 150-250 g pass", test_case_d),
    ]
    all_passed = True
    for name, test_fn in tests:
        try:
            res = test_fn()
            print(f"{name}: PASS")
        except Exception as e:
            print(f"{name}: FAIL ({e})")
            all_passed = False
    
    if not all_passed:
        sys.exit(1)
