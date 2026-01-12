"""
Quick tests for spatial_parser.
"""
from spatial_parser import (
    extract_connected_components,
    track_objects,
    analyze_training_example,
    describe_objects,
    describe_dynamics,
    analyze_task,
)

# Simple test grids
# Grid legend: 0=background, 1=red, 2=blue
# Two objects: a 2x2 red block at (1,1) and a single blue pixel at (4,0)
grid_in = [
    [0,0,0,0,2],
    [0,1,1,0,0],
    [0,1,1,0,0],
    [0,0,0,0,0],
]
# Output: red block moved right by +1, blue pixel moved down by +1
grid_out = [
    [0,0,0,0,0],
    [0,0,1,1,0],
    [0,0,1,1,0],
    [0,0,0,0,2],
]

if __name__ == "__main__":
    objs_in = extract_connected_components(grid_in)
    objs_out = extract_connected_components(grid_out)

    print("Input objects:")
    for line in describe_objects(objs_in):
        print(" -", line)

    print("\nOutput objects:")
    for line in describe_objects(objs_out):
        print(" -", line)

    tracks = track_objects(objs_in, objs_out)
    print("\nTracks:")
    for t in tracks:
        print(" -", t)

    example = {"input": grid_in, "output": grid_out}
    analysis = analyze_training_example(example)
    print("\nDynamic features:")
    for s in analysis["dynamic_features"]:
        print(" -", s)

    # Aggregate
    agg = analyze_task([example])
    print("\nSummary:")
    for s in agg["summary"]:
        print(s)
