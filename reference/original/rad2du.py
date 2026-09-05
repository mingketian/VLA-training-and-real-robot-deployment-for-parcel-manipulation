import math

rad_list = [-0.86,0.58,0.65,1.65,-1.81,0.47,0.13]

degree_list = []

for i in rad_list:
    degree_list.append(math.degrees(i))

print(degree_list)

tgt_rad_list = []
tgt_degree_list = [-49.27,10.34,37.24,94.54,-103.70,39.66,44.36]
for i in tgt_degree_list:
    tgt_rad_list.append(math.radians(i))

print(tgt_rad_list)