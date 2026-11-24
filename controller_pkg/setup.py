import os
from glob import glob
from setuptools import setup

pkg = 'controller_pkg'
setup(
    name=pkg,
    version='0.1.0',
    packages=[pkg],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + pkg]),
        ('share/' + pkg, ['package.xml']),
        ('share/' + pkg + '/launch', glob('launch/*.py')),
        (os.path.join('share', pkg, 'models'), glob('models/*.onnx')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={'console_scripts': [
        'time_trial = controller_pkg.time_trial:main',
        'il_logger = controller_pkg.il_logger:main',
        'driver = controller_pkg.driver:main',
        'clue_node = controller_pkg.clue_node:main',
    ]},

)
