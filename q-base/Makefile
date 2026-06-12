ql: device.cu host.cu
	nvcc --ptxas-options=-v -O2 -maxrregcount=64 host.cu -o ql
