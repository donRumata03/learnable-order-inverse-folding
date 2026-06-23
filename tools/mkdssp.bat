@echo off
set "DSSP_ENV=%~dp0..\external\micromamba\envs\dssp"
set "PATH=%DSSP_ENV%\Library\bin;%DSSP_ENV%;%PATH%"
set "LIBCIFPP_DATA_DIR=%DSSP_ENV%\share\libcifpp"
"%DSSP_ENV%\Library\bin\mkdssp.exe" %*
