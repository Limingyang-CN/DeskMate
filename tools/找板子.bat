@echo off
chcp 65001 >nul 2>&1
title 查找 Jetson Nano
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Find-Jetson.ps1"
if errorlevel 1 pause
