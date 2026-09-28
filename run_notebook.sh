#!/bin/bash

notebook=$1
python_version=${2:-3.10.12}

# Get the directory of the notebook
notebook_dir=$(dirname "$notebook")

echo "Running: $notebook (Python $python_version)"

# Create Images directory if it doesn't exist
mkdir -p "$notebook_dir/Images"

# Activate appropriate conda environment
if [ "$python_version" = "3.14.0" ]; then
    source activate colomoto
else
    source activate my_env
fi

# Change to notebook directory and run
temp_output=$(mktemp)
output=$(cd "$notebook_dir" && python -m jupyter nbconvert --to notebook --execute "$(basename "$notebook")" --output "$temp_output" 2>&1)
exit_code=$?

# Clean up temp file
rm -f "$temp_output"

if [ $exit_code -eq 0 ]; then
    echo "✓ $notebook passed"
else
    echo "✗ $notebook failed:"
    echo "$output"
fi

# Deactivate when done
conda deactivate
