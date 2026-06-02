import random

def creation(n=10):
    number_list = []
    operations = []
    for i in range(n):
        number_list.append(random.randint(1,n))
        if i > 0: #We need n-1 operations
            operations.append(random.randint(1,4)) #1 is "+" , 2 is "-" 3, is "*" and 4 is "/"
    result = number_list[0]
    for i in range(n-1):
        if operations[i] == 1:
            result += number_list[i+1]
        if operations[i] == 2:
            result -= number_list[i+1]
        if operations[i] == 3:
            result *= number_list[i+1]
        if operations[i] == 4:
            if result % number_list[i+1] != 0:
                result += number_list[i+1]
            else:
                result /= number_list[i+1]
    
    return number_list, int(result)
    