@echo off
cd /d "%~dp0.."
call ..\.venv-v2\Scripts\activate.bat
pip install -q transformers pandas pyarrow
echo training started, log: askpdf\ce2.log
python -u ce\train_ce.py --out runs\ce2 --data data_squad --epochs 4 > ce2.log 2>&1
python ce\export_ce.py runs\ce2\best out\ce2 >> ce2.log 2>&1
echo finished, see ce2.log
pause
