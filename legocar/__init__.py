from .params import NOMINAL, CarParams, sample_params
from .courses import Course, CourseConfig, generate_course

try:  # gymnasium is optional so Isaac Sim's Python can import the package
    from gymnasium.envs.registration import register

    register(id="LegoCar-v0", entry_point="legocar.env:LegoCarEnv")
except ImportError:
    pass

__all__ = ["NOMINAL", "CarParams", "sample_params", "Course", "CourseConfig", "generate_course"]
