import sys
import os

# Add the current directory to sys.path so we can import neurogit
sys.path.append(os.getcwd())

from neurogit.demo import run_demo

def main():
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        run_demo()
    else:
        print("NeuroGit CLI")
        print("Usage: python neurogit/cli.py demo")

if __name__ == "__main__":
    main()
