from setuptools import setup, find_packages

# The full real-time emulator (web UI, mac802154_hwsim radios, DRL agents) needs the
# pinned stack in requirements.txt (installed by install.sh).  The discrete-event
# simulator in ssdwsn.sim only needs the standard library (numpy is optional).
with open('requirements.txt') as f:
    emulator_requirements = [r.strip() for r in f if r.strip() and not r.startswith('#')]

setup(
    name='ssdwsn',
    version='0.2',
    packages=find_packages(exclude=('tests', 'examples')),
    package_data={'ssdwsn.sim': ['replay_viewer.html']},
    url='https://github.com/moalsaeedi/ssdwsn',
    author='Mohd Alsaeedi',
    description='Scalable Software-Defined Wireless Sensor Networks: emulator and discrete-event simulator',
    python_requires='>=3.9',
    install_requires=[],
    extras_require={
        'emulator': emulator_requirements,
        'rl': ['numpy'],
        'video': ['playwright'],
        'test': ['pytest'],
    },
    entry_points=dict(console_scripts=[
        'ssdwsn-sim=ssdwsn.sim.__main__:main',
    ])
)
