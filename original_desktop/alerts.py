import platform
import subprocess

def alert(message):
    print("\\n🚨 " + message)
    try:
        if platform.system() == "Windows":
            import winsound
            winsound.Beep(1000, 350)
            winsound.Beep(1400, 250)
        elif platform.system() == "Darwin":
            subprocess.run(["say", message], check=False)
        else:
            print("\\a", end="")
    except Exception:
        pass
