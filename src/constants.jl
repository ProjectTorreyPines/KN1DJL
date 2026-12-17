H_MASS = 1.6726231e-27
Q = 1.6021765e-19
K_BOLTZ = 1.380658e-23
TWALL = 293.0*K_BOLTZ/Q

const DEFAULT_CONFIG_PATH = normpath(joinpath(@__DIR__, "..", "config.json"))

default_config_path()::String = DEFAULT_CONFIG_PATH
