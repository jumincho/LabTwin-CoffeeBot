from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent.parent/'studio')
src=Path('model.py').read_text().replace('LabTwin.usdc','BrewLab.usdc').replace("'layout.json'","'brew_layout.json'")
assert 'cup(0,-.143,.059,True)' in src
src=src.replace('cup(0,-.143,.059,True)','pass').replace('collision((0,0,.189),(.254,.446,.378))','''collision((0,.073,.186),(.246,.319,.338))
    collision((0,-.101,.274),(.25,.104,.151))
    collision((0,-.134,.028),(.225,.134,.055))''')
exec(compile(src,'brew_model','exec'),{'__file__':str(Path('model.py').resolve())})
