import os

print("Current working directory:", os.getcwd())
print("\nFiles and folders in current directory:")
for item in os.listdir('.'):
    print(f"  {item}")
    if os.path.isdir(item):
        print(f"    Contents of {item}: {os.listdir(item)}")