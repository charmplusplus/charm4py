"""How charmrun.start finds the program among its arguments (program_first).

Run: python -m charmrun.start tests/launcher/program_first.py +p1   (and +p2)

Charm++ options given before the program (python -m charmrun.start +p2
++server x.py ++server-port 1234, ++interactive) are moved after the program's
arguments; the program's own arguments are not changed; with no program the
launcher prints its usage.
"""
import os
import sys
from charm4py import charm
from charmrun.start import program_first

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, 'program_first.py')            # a .py file
EXE = os.path.join(HERE, os.pardir, 'exec.sh')          # an executable
PYTHON = sys.executable
INTERACTIVE = ['-m', 'charm4py.interactive']

CASES = [
    # the program first: nothing changes
    ([PY, 'a b', '--flag', '-x', '++foo', '+bar', '+p2'],
     [PY, 'a b', '--flag', '-x', '++foo', '+bar', '+p2']),
    ([PY, '--help'], [PY, '--help']),
    ([PYTHON, '-m', 'charm4py.interactive', '++local', '+p4'],
     [PYTHON, '-m', 'charm4py.interactive', '++local', '+p4']),
    ([EXE, PYTHON, PY, '+p4'], [EXE, PYTHON, PY, '+p4']),
    # options before the program move after its arguments
    (['+p2', PY], [PY, '+p2']),
    (['+p2', '++server', '++local', PY, '++server-port', '1234'],
     [PY, '++server-port', '1234', '+p2', '++server', '++local']),
    (['++server-port', '1234', PY, 'a b', '--flag'], [PY, 'a b', '--flag', '++server-port', '1234']),
    (['+p', '4', PY], [PY, '+p', '4']),
    (['+balancer', 'GreedyLB', PY], [PY, '+balancer', 'GreedyLB']),
    (['+restart', HERE, PY], [PY, '+restart', HERE]),
    (['++server-auth', PY, PY, 'x'], [PY, 'x', '++server-auth', PY]),
    (['+p2', EXE, PYTHON, PY], [EXE, PYTHON, PY, '+p2']),
    (['+p2', '-m', 'mod', '-x'], ['-m', 'mod', '-x', '+p2']),
    (['+p2', '-h'], ['-h', '+p2']),
    # after only known options, the next token is the program, whatever it is
    (['+p2', 'myscript', '--flag'], ['myscript', '--flag', '+p2']),
    (['+p', '2', 'myscript', 'data.py'], ['myscript', 'data.py', '+p', '2']),
    (['++local', '+pe', '2', 'app.pyz', '-v'], ['app.pyz', '-v', '++local', '+pe', '2']),
    (['+pe2', '+p2', HERE, '-v'], [HERE, '-v', '+pe2', '+p2']),
    (['+p2', '++server', 'noext', '--flag'], ['noext', '--flag', '+p2', '++server']),
    (['+balancer', 'GreedyLB', 'myscript', '-x'], ['myscript', '-x', '+balancer', 'GreedyLB']),
    (['+p2', '+LBDebug', '1', 'noext', '-v'], ['noext', '-v', '+p2', '+LBDebug', '1']),
    (['+p2', '+LBDebug', 'noext', '-v'], ['noext', '-v', '+p2', '+LBDebug']),
    (['+LBDebug', PY], [PY, '+LBDebug']),
    (['+p2', '+LBPeriod', '0.5', 'noext'], ['noext', '+p2', '+LBPeriod', '0.5']),
    (['+pemap', '0-3', '+traceroot', 'tr', '+logsize', '100', 'noext', 'a'],
     ['noext', 'a', '+pemap', '0-3', '+traceroot', 'tr', '+logsize', '100']),
    # after an unknown option, the first token that looks like a program (the
    # tokens before it are option values)
    (['+p2', '+unknown', 'value', PY, 'a'], [PY, 'a', '+p2', '+unknown', 'value']),
    (['+unknown', 'value', EXE, PYTHON, PY], [EXE, PYTHON, PY, '+unknown', 'value']),
    # none looks like a program: the first token is the program (Python reports it)
    (['+p2', 'no_such_program', '+x'], ['no_such_program', '+x', '+p2']),
    (['+unknown', 'value', 'noext'], ['value', 'noext', '+unknown']),
    # the interactive shell
    (['+p2', '++interactive'], INTERACTIVE + ['+p2']),
    (['++interactive', '+p2', '+balancer', 'GreedyLB'], INTERACTIVE + ['+p2', '+balancer', 'GreedyLB']),
    # no program
    ([], None),
    (['+p2'], None),
    (['+p', '2'], None),
    (['+p'], None),
]


def main(args):
    for given, expected in CASES:
        got = program_first(given)
        if got != expected:
            charm.abort('FAIL program_first(%r) is %r, expected %r' % (given, got, expected))
    try:
        program_first(['+p2', '++interactive', PY])
    except ValueError:
        pass
    else:
        charm.abort('FAIL program_first: ++interactive with a program was accepted')
    print('program_first: %d cases OK' % len(CASES))
    charm.exit()


charm.start(main)
