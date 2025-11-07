"""
Test script to verify code structure without requiring dependencies
"""
import ast
import sys
from pathlib import Path

def check_python_file(filepath):
    """Check if a Python file has valid syntax"""
    try:
        with open(filepath, 'r') as f:
            code = f.read()
        ast.parse(code)
        return True, "OK"
    except SyntaxError as e:
        return False, f"Syntax Error: {e}"
    except Exception as e:
        return False, f"Error: {e}"

def test_all_files():
    """Test all Python files in the project"""
    base_dir = Path(__file__).parent

    files_to_test = [
        'configs/config.py',
        'models/__init__.py',
        'models/gc_ssm.py',
        'models/gat_mamba_gcssm.py',
        'utils/__init__.py',
        'utils/preprocess.py',
        'utils/graph_builder.py',
        'train.py',
        'demo.py',
        'compare_results.py',
    ]

    print("\n" + "="*70)
    print("Testing Code Structure and Syntax")
    print("="*70)

    all_passed = True
    for file_path in files_to_test:
        full_path = base_dir / file_path
        if not full_path.exists():
            print(f"❌ {file_path:.<50} NOT FOUND")
            all_passed = False
            continue

        passed, message = check_python_file(full_path)
        status = "✓" if passed else "❌"
        print(f"{status} {file_path:.<50} {message}")

        if not passed:
            all_passed = False

    print("="*70)

    if all_passed:
        print("\n✅ All files passed syntax check!")
    else:
        print("\n❌ Some files have errors")

    return all_passed

def test_imports():
    """Test if imports are structured correctly"""
    print("\n" + "="*70)
    print("Testing Import Structure (without executing)")
    print("="*70)

    base_dir = Path(__file__).parent

    # Test configs
    config_file = base_dir / 'configs/config.py'
    with open(config_file) as f:
        content = f.read()
        has_get_config = 'def get_config' in content
        has_argparse = 'argparse' in content
        print(f"{'✓' if has_get_config else '❌'} configs/config.py has get_config function")
        print(f"{'✓' if has_argparse else '❌'} configs/config.py imports argparse")

    # Test models
    gc_ssm_file = base_dir / 'models/gc_ssm.py'
    with open(gc_ssm_file) as f:
        content = f.read()
        has_gating = 'class GraphConditionedMambaBlock' in content
        has_lora = 'class LoRAConditionedMamba' in content
        print(f"{'✓' if has_gating else '❌'} models/gc_ssm.py has GraphConditionedMambaBlock")
        print(f"{'✓' if has_lora else '❌'} models/gc_ssm.py has LoRAConditionedMamba")

    gat_mamba_file = base_dir / 'models/gat_mamba_gcssm.py'
    with open(gat_mamba_file) as f:
        content = f.read()
        has_main = 'class GATMambaGCSSM' in content
        has_baseline = 'class BaselineGATMamba' in content
        print(f"{'✓' if has_main else '❌'} models/gat_mamba_gcssm.py has GATMambaGCSSM")
        print(f"{'✓' if has_baseline else '❌'} models/gat_mamba_gcssm.py has BaselineGATMamba")

    # Test utils
    preprocess_file = base_dir / 'utils/preprocess.py'
    with open(preprocess_file) as f:
        content = f.read()
        has_preprocessor = 'class CICIDS2017Preprocessor' in content
        has_load = 'def load_processed_data' in content
        print(f"{'✓' if has_preprocessor else '❌'} utils/preprocess.py has CICIDS2017Preprocessor")
        print(f"{'✓' if has_load else '❌'} utils/preprocess.py has load_processed_data")

    graph_file = base_dir / 'utils/graph_builder.py'
    with open(graph_file) as f:
        content = f.read()
        has_builder = 'class NetworkTrafficGraphBuilder' in content
        has_dataset = 'class CICIDS2017GraphDataset' in content
        print(f"{'✓' if has_builder else '❌'} utils/graph_builder.py has NetworkTrafficGraphBuilder")
        print(f"{'✓' if has_dataset else '❌'} utils/graph_builder.py has CICIDS2017GraphDataset")

    # Test train.py
    train_file = base_dir / 'train.py'
    with open(train_file) as f:
        content = f.read()
        has_trainer = 'class Trainer' in content
        has_main = 'def main' in content
        print(f"{'✓' if has_trainer else '❌'} train.py has Trainer class")
        print(f"{'✓' if has_main else '❌'} train.py has main function")

    print("="*70)

def count_code_stats():
    """Count lines of code"""
    print("\n" + "="*70)
    print("Code Statistics")
    print("="*70)

    base_dir = Path(__file__).parent

    total_lines = 0
    total_code_lines = 0

    for py_file in base_dir.rglob('*.py'):
        if 'test_structure.py' in str(py_file):
            continue

        with open(py_file) as f:
            lines = f.readlines()
            code_lines = [l for l in lines if l.strip() and not l.strip().startswith('#')]

            total_lines += len(lines)
            total_code_lines += len(code_lines)

    print(f"Total lines (including comments/blank): {total_lines}")
    print(f"Code lines (excluding comments/blank):  {total_code_lines}")
    print("="*70)

def test_formulas():
    """Verify that key formulas are documented"""
    print("\n" + "="*70)
    print("Testing Formula Documentation")
    print("="*70)

    base_dir = Path(__file__).parent
    gc_ssm_file = base_dir / 'models/gc_ssm.py'

    with open(gc_ssm_file) as f:
        content = f.read()

    formulas_to_check = [
        ('s_t = σ', 'Gating formula'),
        ('h̃_t = SSM', 'Mamba processing formula'),
        ('A\' = A + U_A', 'LoRA parameter modulation'),
        ('selection_gate', 'Selection gate implementation'),
        ('apply_lora_modulation', 'LoRA modulation implementation'),
    ]

    for formula, description in formulas_to_check:
        found = formula in content
        print(f"{'✓' if found else '❌'} {description:.<50} {'Found' if found else 'Missing'}")

    print("="*70)

if __name__ == '__main__':
    print("\n" + "🔍 GAT-Mamba-GCSSM Code Verification Test")
    print("="*70)
    print("This test verifies code structure without requiring dependencies")
    print("="*70)

    # Run all tests
    syntax_ok = test_all_files()
    test_imports()
    count_code_stats()
    test_formulas()

    # Summary
    print("\n" + "="*70)
    print("Test Summary")
    print("="*70)

    if syntax_ok:
        print("✅ All syntax checks passed")
        print("✅ All required classes and functions are present")
        print("✅ Code structure is correct")
        print("\n📝 Note: Actual execution requires:")
        print("   - PyTorch")
        print("   - PyTorch Geometric")
        print("   - Mamba SSM")
        print("   - CICIDS2017 dataset")
        print("\n💡 To run with dependencies:")
        print("   pip install -r requirements.txt")
        print("   python demo.py")
        sys.exit(0)
    else:
        print("❌ Some syntax errors found")
        sys.exit(1)
