# Global SAFE config

MAX_VRAM_GB = 10.5

DTYPE = "float32"  # ML classique → CPU
USE_GPU = False

RANDOM_STATE = 42

# Feature windows (heures)
WINDOWS = [6, 12, 24, 48, 72]

# Label horizon (heures)
FAILURE_HORIZON = 24

# Train / validation split
TRAIN_RATIO = 0.8

# RandomForest constraints
RF_N_ESTIMATORS = 300
RF_MAX_DEPTH = 12
RF_MIN_SAMPLES_LEAF = 50
