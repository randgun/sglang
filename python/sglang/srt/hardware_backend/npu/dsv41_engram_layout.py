"""DeepSeek V4.1 Flash layout supported by the Ascend Engram gates."""

ENGRAM_HC_MULT = 4
ENGRAM_HIDDEN_SIZE = 5_120
ENGRAM_HIDDEN_SHAPE = (ENGRAM_HC_MULT, ENGRAM_HIDDEN_SIZE)

# Each HC copy has a key in the projection. All copies share one value.
ENGRAM_KV_COPIES = ENGRAM_HC_MULT + 1
ENGRAM_KV_WIDTH = ENGRAM_KV_COPIES * ENGRAM_HIDDEN_SIZE
