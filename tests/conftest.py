"""Keep the automatic simulation run log out of the project's reports/ folder during tests."""
import os

os.environ["QUANT_SIM_LOG"] = "off"
