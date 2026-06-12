#/bin/sh
list=("1" "2" "3" "4" "5" "6" "7" "8" "9" "10")
data=ft_surrogate
for LAG in ${list[@]}
do
    ./parachaos ~/qubo_instance/Gset/G1 ../chaos/"$data".csv "$LAG" > ./log/"$data"_lag"$LAG"_G1
    ./parachaos ~/qubo_instance/Gset/G6 ../chaos/"$data".csv "$LAG" > ./log/"$data"_lag"$LAG"_G6
    ./parachaos ~/qubo_instance/Gset/G11 ../chaos/"$data".csv "$LAG" > ./log/"$data"_lag"$LAG"_G11
    ./parachaos ~/qubo_instance/Gset/G14 ../chaos/"$data".csv "$LAG" > ./log/"$data"_lag"$LAG"_G14
    ./parachaos ~/qubo_instance/Gset/G18 ../chaos/"$data".csv "$LAG" > ./log/"$data"_lag"$LAG"_G18
done
# grep "Best" log
