import os
import stat
import pwd
import grp
import time

def ls_l(file_path):
    st = os.stat(file_path)
    mode = st.st_mode

    if stat.S_ISDIR(mode):
        file_type = 'd'
    elif stat.S_ISLNK(mode):
        file_type = 'l'
    else:
        file_type = '-'

    perms = [
        (stat.S_IRUSR, 'r'), (stat.S_IWUSR, 'w'), (stat.S_IXUSR, 'x'),
        (stat.S_IRGRP, 'r'), (stat.S_IWGRP, 'w'), (stat.S_IXGRP, 'x'),
        (stat.S_IROTH, 'r'), (stat.S_IWOTH, 'w'), (stat.S_IXOTH, 'x'),
    ]
    perm_str = ''.join([p if mode & m else '-' for m, p in perms])

    # Owner, group
    try:
        import pwd
        user = pwd.getpwuid(st.st_uid).pw_name
    except (KeyError, ImportError):
        user = "root"

    try:
        import grp
        group = grp.getgrgid(st.st_gid).gr_name
    except (KeyError, ImportError):
        group = "root"

    # Size
    size = st.st_size

    # Last modification time
    mtime = time.strftime('%b %d %H:%M', time.localtime(st.st_mtime))

    # File name
    name = os.path.basename(file_path)

    print(f"{file_type}{perm_str} 1 {user} {group} {size} {mtime} {name}", flush=True)
