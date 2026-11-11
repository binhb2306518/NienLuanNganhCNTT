@echo off
title He Thong Phat Hien Vi Pham Giao Thong - PyQt6 Demo
cd /d D:\NIENLUANNGANH
echo Dang khoi dong giao dien he thong...
.\venv_nln\Scripts\python.exe main.py
if errorlevel 1 (
    echo.
    echo Co loi xay ra khi chay ung dung.
    pause
)

