import time
import subprocess
import sys
if sys.version_info[0] < 3:
    print("auto_test requires Python 3")
    exit(1)
import os
import shutil
from collections import defaultdict
import json
import argparse
import importlib.util


if len(sys.argv) == 2 and sys.argv[1] == '-version_check':
    exit(sys.version_info[0])

parser = argparse.ArgumentParser(description='Run the Charm4py test suite (test_config.json)')
parser.add_argument('--keep-going', action='store_true',
                    help='after a failing test, run the remaining ones; list the failures at the end')
parser.add_argument('--require-all', action='store_true',
                    help='fail, before running any test, if a package that a test lists in '
                         '"requires" is missing, instead of skipping that test (used by CI)')
cmdline = parser.parse_args()

# the tests write to the same stdout: print the runner's lines when they happen,
# also when stdout is a file
sys.stdout.reconfigure(line_buffering=True)


def searchForPython(python_implementations):
    py3_exec = None
    py3_exec = shutil.which('python3')
    if py3_exec is None:
        exec_str = shutil.which('python')
        if exec_str is not None:
            version = subprocess.call([exec_str, 'auto_test.py', '-version_check'])
            if version >= 3:
                py3_exec = exec_str
    if py3_exec is None:
        print("WARNING: Python 3 executable not found for auto_test. If desired, set manually")
    else:
        python_implementations.add((3, py3_exec))


# ----------------------------------------------------------------------------------
TIMEOUT = 120  # timeout for each test (in seconds)
CHARM_QUIET_AFTER_NUM_TESTS = 5

commonArgs = ['++local']
# Reconverse builds have no charmrun binary: charmrun.start launches their
# processes itself (and drops ++local; other ++ options would reach the program)
if os.path.isfile('charmrun/charmrun'):
    launcher = ['charmrun/charmrun']
    reconverse = False
else:
    launcher = [sys.executable, '-m', 'charmrun.start']
    reconverse = True
default_num_processes = int(os.environ.get('CHARM4PY_TEST_NUM_PROCESSES', 4))

try:
    import numba
    numbaInstalled = True
except:
    numbaInstalled = False

# device tests need cupy and a CUDA or HIP build of Charm++
try:
    import cupy
    from charm4py import _ckdyn
    deviceSupport = bool(_ckdyn.has_device_support())
except Exception:
    deviceSupport = False

# search for python executables
python_implementations = set()   # python implementations can also be added here manually
searchForPython(python_implementations)

interfaces = ['cython']

with open('test_config.json', 'r') as infile:
    tests = json.load(infile)

# python -m (python -m charm4py.interactive, python -m charmrun.start) imports
# from the current directory first. In the source tree that is the source
# package, which has no extension module unless charm4py is installed with
# pip install -e: check before the first test fails on it.
# the launcher runs with the interpreter running auto_test.py, which can differ
# from the python3 on PATH that runs the tests
if reconverse:
    check = subprocess.run([sys.executable, '-c', 'import charmrun.start'],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True)
    if check.returncode != 0:
        print(check.stdout.rstrip())
        print('\nERROR: ' + sys.executable + ' (running auto_test.py, and so the launcher\n'
              'python -m charmrun.start) cannot import charmrun. Run auto_test.py with the\n'
              'python of the environment where charm4py is installed.')
        exit(1)

for version, python in sorted(python_implementations):
    check = subprocess.run([python, '-c', 'from charm4py import _ckdyn'],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True)
    if check.returncode != 0:
        print(check.stdout.rstrip())
        print('\nERROR: ' + python + ' cannot import charm4py._ckdyn from ' + os.getcwd() + '.')
        if os.path.isdir('charm4py'):
            print('The charm4py directory of the source tree shadows the installed package\n'
                  'here, which works only with an editable install (pip install -e). Run the\n'
                  'tests from a copy outside the source tree:\n\n'
                  '    D=$(mktemp -d)\n'
                  '    cp -r auto_test.py test_config.json tests examples "$D"\n'
                  '    cd "$D" && python auto_test.py\n')
        exit(1)

# a test whose "requires" lists a package that is not installed is skipped
missing_packages = {}
for test in tests:
    for package in test.get('requires', []):
        if package not in missing_packages:
            missing_packages[package] = importlib.util.find_spec(package) is None
if cmdline.require_all and any(missing_packages.values()):
    print('ERROR (--require-all): missing packages that tests require: ' +
          ', '.join(sorted(p for p, missing in missing_packages.items() if missing)))
    exit(1)


def skipReason(test):
    condition = test.get('condition')
    if condition == 'numbaInstalled' and not numbaInstalled:
        return 'numba is not installed'
    if condition == 'not numbaInstalled' and numbaInstalled:
        return 'numba is installed'
    if condition == 'deviceSupport' and not deviceSupport:
        return 'cupy is not installed or this Charm++ build has no device support'
    missing = [p for p in test.get('requires', []) if missing_packages[p]]
    if missing:
        return 'missing ' + ', '.join(missing)
    return None


num_tests = 0
skipped = []
failed = []
durations = defaultdict(dict)
for test in tests:
    name = (test['path'] + ' ' + test.get('args', '')).rstrip()
    reason = skipReason(test)
    if reason is not None:
        skipped.append((name, reason))
        print('SKIPPING test ' + name + ': ' + reason)
        continue
    if 'timeout_override' in test:
        TIMEOUT = test['timeout_override']
    else:
        TIMEOUT = 120
    num_processes = max(test.get('force_min_processes', default_num_processes), default_num_processes)
    for interface in interfaces:
        durations[interface][test['path']] = []
        for version, python in sorted(python_implementations):
            if version < test.get('requires_py_version', -1):
                continue
            additionalArgs = []
            if (num_tests >= CHARM_QUIET_AFTER_NUM_TESTS and '++quiet' not in commonArgs
                    and not reconverse):
                additionalArgs.append('++quiet')
            cmd = list(launcher)
            if test.get('prefix'):
                cmd += [test['prefix']]
            if not test.get('interactive', False):
                cmd += [python] + [test['path']]
            else:
                cmd += [python] + ['-m', 'charm4py.interactive']
            if 'args' in test:
                cmd += test['args'].split(' ')
            cmd += commonArgs
            cmd += ['+p' + str(num_processes), '+libcharm_interface', interface]
            cmd += additionalArgs
            print('Test command is ' + ' '.join(cmd))
            startTime = time.time()
            stdin = None
            if test.get('interactive', False):
                stdin = open(test['path'])
            p = subprocess.Popen(cmd, stdin=stdin)
            try:
                rc = p.wait(TIMEOUT)
            except subprocess.TimeoutExpired:
                print("Timeout (" + str(TIMEOUT) + " secs) expired when running " + test['path'] + ", Killing process")
                # charmrun.start passes SIGTERM on to the job's processes; a
                # SIGKILL would leave them running
                p.terminate()
                try:
                    p.wait(15)
                except subprocess.TimeoutExpired:
                    p.kill()
                rc = -1
            if rc != 0:
                print("ERROR running test " + test['path'] + " with " + python)
                if not cmdline.keep_going:
                    exit(1)
                failed.append(name)
            else:
                elapsed = round(time.time() - startTime, 3)
                durations[interface][test['path']].append(elapsed)
                print("\n\n--------------------- TEST PASSED (in " + str(elapsed) + " secs) ---------------------\n\n")
                num_tests += 1


if failed:
    print(str(len(failed)) + " TESTS FAILED (" + str(num_tests) + " passed, " +
          str(len(skipped)) + " skipped):")
    for test in failed:
        print("  " + test)
else:
    print("ALL TESTS (" + str(num_tests) + ") PASSED, " + str(len(skipped)) + " SKIPPED")
for name, reason in skipped:
    print("  skipped " + name + ": " + reason)
print("Durations:")
for interface in interfaces:
    print("\n---", interface, "---")
    for test, results in sorted(durations[interface].items()):
        print(test + ": " + str(results))

if failed:
    exit(1)
