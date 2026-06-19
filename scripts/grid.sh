#!/usr/bin/env bash

for i in {1..1000}; do
    srun -p einc -c 64 --pty apptainer exec --app dls /containers/stable/latest python projects/paper/nirdata/scripts/debug_test_braille.py  
done