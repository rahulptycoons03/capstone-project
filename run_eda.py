import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

IN_PATH = 'notebooks/01_data_exploration.ipynb'
OUT_PATH = 'notebooks/01_data_exploration_out.ipynb'

nb = nbformat.read(IN_PATH, as_version=4)
client = NotebookClient(nb, timeout=1200, kernel_name='python3')
try:
    client.execute()
    nbformat.write(nb, OUT_PATH)
    print(f'Executed notebook saved to {OUT_PATH}')
except CellExecutionError as e:
    print('Execution failed:', e)
    nbformat.write(nb, OUT_PATH)
    print(f'Partial output saved to {OUT_PATH}')
