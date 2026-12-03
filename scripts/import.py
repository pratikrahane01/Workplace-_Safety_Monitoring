import os
from roboflow import Roboflow

api_key = os.getenv("ROBOFLOW_API_KEY")
if not api_key:
    raise RuntimeError("Set the ROBOFLOW_API_KEY environment variable before running this script.")

rf = Roboflow(api_key=api_key)
project = rf.workspace("interns-workspace-eyboo").project("ppe_construction-bzojy")
version = project.version(2)
dataset = version.download("yolov11")
                