# PNG to DXF Converter
## Prerequisites:
Broadly speaking you just need a python interpreter with `opencv-python` and `ezdxf` installed. My recommended way of getting set up is with `uv`:
1. `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. `uv venv --python 3.11`
3. `source .venv/bin/activate`
4. `uv pip install -r requirements.txt`

## How to use:
0. `source .venv/bin/activate` (if you're using `uv` like I recommend)
1. `python3 main.py` 
2. Enter the path of the file you want to use
3. Look in the `debug` folder that is created for your dxf file. If you have run the tool multiple times it will create multiple files with the timestamp on them.