#!/bin/bash
# autograder entry point: bash run.sh <questions_txt> <predictions_out>
# source .env for local development if present
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi
python3 evaluate_rag_model.py "$1" "$2"
