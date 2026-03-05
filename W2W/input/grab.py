with open("HBM_footprint_A_output.bmap") as f:
    nets = set(line.split()[5] for line in f if line.strip() and not line.startswith("#"))
print(sorted(nets))