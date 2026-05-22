cd ../build

sudo setcap 'cap_sys_nice=eip' main_app

sudo ./main_app ../data/models/singletask_cry_model_int8.tflite > running.log