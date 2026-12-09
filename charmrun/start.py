import sys
import os
import os.path


USAGE = """
usage: python -m charmrun.start [+pN] [options] program.py [arguments]
       python -m charmrun.start [+pN] [options] [python options] -m module [arguments]
       python -m charmrun.start [+pN] ++interactive

Starts N processes of a Charm4py program on this machine, one PE each
(default N=1). Charm++ options (+x and ++x, such as ++server ++server-port
1234) may come before or after the program; arguments after the program
are passed to it. ++interactive starts the interactive shell.
"""

def executable_is_python(args):
    """
    Determines whether the first executable passed to args is a
    Python file. Other valid examples include analysis tools
    such as Perf that will run the actual Python program.

    Note: Returns true if no executable was found or if an executable
    was found and that executable is a Python file.
    """
    def is_exe(fpath):
        return os.path.isfile(fpath) and os.access(fpath, os.X_OK)

    def is_pyfile(fpath):
        return os.path.isfile(fpath) and fpath.endswith(".py")
    for each in args:
        if is_pyfile(each):
            return True
        if is_exe(each):
            return False
    # No executable was found, but we'll let Python tell us
    return True


def nodelist_islocal(filename, regexp):
    if not os.path.exists(filename):
        # it is an error if filename doesn't exist, but I'll let charmrun print
        # the error. don't add ++local so that charmrun detects it
        return False
    with open(filename, 'r') as f:
        for line in f:
            m = regexp.search(line)
            if m is not None and m.group(1) not in {'localhost', '127.0.0.1'}:
                return False
    return True


def checkNodeListLocal(args):
    import re
    regexp = re.compile(r"^\s*host\s+(\S+)\s*$")

    try:
        i = args.index('++nodelist')
    except ValueError:
        i = -1
    if i != -1:
        return nodelist_islocal(args[i+1], regexp)

    if 'NODELIST' in os.environ:
        return nodelist_islocal(os.environ['NODELIST'], regexp)

    nodelist_cur_dir = os.path.join(os.getcwd(), 'nodelist')
    if os.path.exists(nodelist_cur_dir):
        return nodelist_islocal(nodelist_cur_dir, regexp)

    nodelist_home_dir = os.path.join(os.path.expanduser('~'), '.nodelist')
    if os.path.exists(nodelist_home_dir):
        return nodelist_islocal(nodelist_home_dir, regexp)

    return True


def reconverse_runtime_is_installed():
    package_root = os.path.dirname(os.path.dirname(__file__))
    library_dir = os.path.join(package_root, 'charm4py', '.libs')
    return any(os.path.isfile(os.path.join(library_dir, filename))
               for filename in ('reconverse',
                                'libcharm4py_reconverse.dylib',
                                'libcharm4py_reconverse.so'))


# options before the program that always take the next token as their value
VALUE_OPTIONS = {'+p', '+pe', '++server-port', '++server-auth', '+balancer', '+restart',
                 '+libcharm_interface'}


def looks_like_program(arg):
    """Whether ``arg``, given after Charm++ options, can start the program: a
    Python option (``-m mod``, ``-u``...), a .py file, or an executable file."""
    if arg.startswith('-') or arg.endswith('.py'):
        return True
    return os.path.isfile(arg) and os.access(arg, os.X_OK)


def is_process_count_option(arg):
    """Whether ``arg`` is one of the options reconverse_args takes out."""
    return (arg in ('+p', '+pe', '++local') or
            (arg.startswith('+pe') and arg[3:].isdigit()) or
            (arg.startswith('+p') and arg[2:].isdigit()))


def program_first(args):
    """Puts the program first, as Python and the runtime need it.

    Charm++ options (``+x``, ``++x`` and their values) given before the program
    are moved after the program's arguments, where the runtime reads them from
    argv: ``+p2 ++server x.py a`` becomes ``x.py a +p2 ++server``. After only
    +pN and ++local, the next token is the program. After other options, a
    token is an option's value if it follows one of VALUE_OPTIONS or does not
    look like a program (looks_like_program); if none looks like a program,
    the first one is taken as the program, so that Python reports it.
    ``++interactive`` before the program stands for ``-m charm4py.interactive``.
    The program's own arguments are not changed.

    Returns the new argument list, or None if no program was given."""
    if not args:
        return None
    if not args[0].startswith('+'):
        return list(args)
    first_value = None
    only_process_count = True   # only +pN and ++local so far
    index = 0
    while index < len(args):
        arg = args[index]
        if arg.startswith('+'):
            only_process_count = only_process_count and is_process_count_option(arg)
            if arg in VALUE_OPTIONS:
                index += 1
        elif only_process_count or looks_like_program(arg):
            break
        elif first_value is None:
            first_value = index
        index += 1
    index = min(index, len(args))
    options = args[:index]
    if '++interactive' in options:
        if index < len(args):
            raise ValueError('++interactive starts the interactive shell, and takes no '
                             'program (' + args[index] + ')')
        return ['-m', 'charm4py.interactive'] + [arg for arg in args if arg != '++interactive']
    if index == len(args):
        if first_value is None:
            return None
        index = first_value
    return args[index:] + args[:index]


def runtime_not_found_message():
    """What start() prints when reconverse_runtime_is_installed() is false."""
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    library_dir = os.path.join(package_root, 'charm4py', '.libs')
    message = ('charmrun: no Charm4py runtime next to this launcher (%s): %s has no '
               'Reconverse library.\n' % (os.path.abspath(__file__), library_dir))
    if not os.path.isfile(os.path.join(package_root, 'pyproject.toml')):
        return message + 'This Charm4py installation is incomplete; reinstall Charm4py.'
    if os.path.realpath(os.getcwd()) == os.path.realpath(package_root):
        return message + (
            'The current directory is an unbuilt Charm4py source tree, and Python imports '
            'charmrun and charm4py from it rather than from an installed Charm4py. Run from '
            'another directory to use the installed Charm4py, or build this tree in place '
            'with "pip install -e ." (see docs/install.rst).')
    return message + (
        package_root + ' is an unbuilt Charm4py source tree. To use an installed Charm4py, '
        'make sure that Python does not import this tree (it may be in PYTHONPATH), or build '
        'this tree in place with "pip install -e ." (see docs/install.rst).')


def reconverse_args(args):
    """Translate Charm++'s +p option to lcrun processes and +pe PEs."""
    translated = []
    num_pes = 1
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in ('+p', '+pe'):
            if index + 1 >= len(args):
                raise ValueError(arg + ' requires a process count')
            num_pes = int(args[index + 1])
            index += 2
        elif arg.startswith('+pe') and arg[3:].isdigit():
            num_pes = int(arg[3:])
            index += 1
        elif arg.startswith('+p') and arg[2:].isdigit():
            num_pes = int(arg[2:])
            index += 1
        elif arg == '++local':
            index += 1
        else:
            translated.append(arg)
            index += 1
    translated.extend(['+pe', str(num_pes)])
    return num_pes, translated


def prepare_file_pmi_dir():
    """Creates the shared rendezvous directory that LCI's file PMI uses when it
    does not know LCT_PMI_FILE_DIR (LCI before uiuc-hpc/lci#203):
    ~/.tmp/lct_pmi_file-<SLURM_JOBID, or 0>/. Every rank creates it when it is
    missing, and when the ranks of a job race to create it the job can fail to
    start or hang (3 of 10 launches on a fresh directory, none of 30 with it
    created first)."""
    import re
    jobid = re.match(r'\d*', os.environ.get('SLURM_JOBID', '')).group()
    home = os.environ.get('HOME', os.path.expanduser('~'))
    path = os.path.join(home, '.tmp', 'lct_pmi_file-' + str(int(jobid or 0)))
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        pass   # the ranks will try, and report it


def launch_reconverse(num_pes, args, grace=5.0):
    """Runs a Reconverse job of ``num_pes`` processes on this machine (see
    _launch_reconverse), with a file-PMI rendezvous directory of its own."""
    import shutil
    import tempfile
    pmi_dir = tempfile.mkdtemp(prefix='lct-pmi-file.')
    try:
        return _launch_reconverse(num_pes, args, grace, pmi_dir)
    finally:
        shutil.rmtree(pmi_dir, ignore_errors=True)


def _launch_reconverse(num_pes, args, grace, pmi_dir):
    """Starts the job's ``num_pes`` processes on this machine and waits for them.

    This does what LCI's ``lcrun`` does (the same bootstrap variables, one
    process per PE, and the rest of the job stopped when a process fails), so
    that a Charm4py installation can start jobs without lcrun, which is a
    script in LCI's source tree. Processes still running ``grace`` seconds
    after that SIGTERM are killed. Returns the first failing process's exit
    code (128 + N for signal N), or 0."""
    import signal
    import subprocess
    import time

    cmd = ([sys.executable] if executable_is_python(args) else []) + list(args)
    env = dict(os.environ)
    # as lcrun: LCI's PMI takes the rank count from the environment and its
    # peers from a file
    env['LCT_PMI_BACKEND'] = 'file,local'
    env['LCT_PMI_FILE_NRANKS'] = str(num_pes)
    # LCI meets in LCT_PMI_FILE_DIR when it is set (uiuc-hpc/lci#203), as
    # lcrun now gives each job; older LCI uses one shared directory per host
    env['LCT_PMI_FILE_DIR'] = pmi_dir
    if num_pes > 1:
        prepare_file_pmi_dir()

    # the job gets a process group of its own, and SIGINT and SIGTERM sent to
    # this process are passed on to all of it
    group = [0]

    def join_group():
        os.setpgid(0, group[0])

    procs = {}
    try:
        for _ in range(num_pes):
            proc = subprocess.Popen(cmd, env=env, preexec_fn=join_group)
            if not group[0]:
                group[0] = proc.pid
            try:
                os.setpgid(proc.pid, group[0])   # whichever of us runs first
            except OSError:
                pass
            procs[proc.pid] = proc
    except OSError as error:
        print('could not start', cmd[0] + ':', error)
        if group[0]:
            os.killpg(group[0], signal.SIGKILL)
        return 1

    def forward(signum, frame):
        try:
            os.killpg(group[0], signum)
        except OSError:
            pass
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, forward)

    def exit_code(status):
        if os.WIFSIGNALED(status):
            return 128 + os.WTERMSIG(status)
        return os.WEXITSTATUS(status)

    result = 0
    deadline = None      # set once the job is being stopped
    while procs:
        if deadline is None:
            pid, status = os.waitpid(-1, 0)
        else:
            pid, status = os.waitpid(-1, os.WNOHANG)
            if pid == 0:
                if time.monotonic() > deadline:
                    try:
                        os.killpg(group[0], signal.SIGKILL)
                    except OSError:
                        pass
                    deadline = float('inf')
                time.sleep(0.05)
                continue
        proc = procs.pop(pid, None)
        if proc is None:
            continue
        proc.returncode = code = exit_code(status)
        if code != 0 and result == 0:
            result = code
            if procs:
                print('charmrun: a process of the job exited with code %d; stopping the '
                      'other %d' % (code, len(procs)), file=sys.stderr, flush=True)
                try:
                    os.killpg(group[0], signal.SIGTERM)
                except OSError:
                    pass
                deadline = time.monotonic() + grace
    return result


def start(args=None):
    if args is None or len(args) == 0:
        args = sys.argv[1:]
    else:
        args = list(args)

    try:
        args = program_first(args)
    except ValueError as error:
        print('charmrun:', error, file=sys.stderr)
        return 2
    if args is None or args[0] in ('-h', '--help'):
        print(USAGE.strip('\n'), file=sys.stdout if args else sys.stderr)
        return 0 if args else 2

    if not reconverse_runtime_is_installed():
        print(runtime_not_found_message(), file=sys.stderr)
        return 1

    try:
        num_pes, args = reconverse_args(args)
    except (ValueError, TypeError) as error:
        print('Invalid Reconverse process count:', error)
        return 1

    return launch_reconverse(num_pes, args)


if __name__ == '__main__':
    sys.exit(start())
