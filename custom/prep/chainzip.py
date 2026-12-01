"""Read a byte-split zip (part_00.zip, part_01.zip, ...) as one seekable stream, without concatenating."""
import io
import os
import zipfile


class ChainedFile(io.RawIOBase):
    def __init__(self, paths):
        self.paths = list(paths)
        self.sizes = [os.path.getsize(p) for p in self.paths]
        self.total = sum(self.sizes)
        self.files = [open(p, "rb") for p in self.paths]
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.total + offset
        return self.pos

    def readinto(self, buf):
        off, i = self.pos, 0
        while i < len(self.sizes) and off >= self.sizes[i]:
            off -= self.sizes[i]
            i += 1
        if i >= len(self.sizes):
            return 0
        self.files[i].seek(off)
        data = self.files[i].read(min(len(buf), self.sizes[i] - off))
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)

    def close(self):
        for f in self.files:
            f.close()
        super().close()


def open_split_zip(directory, prefix="part_"):
    parts = sorted(os.path.join(directory, p) for p in os.listdir(directory)
                   if p.startswith(prefix) and p.endswith(".zip"))
    return zipfile.ZipFile(io.BufferedReader(ChainedFile(parts), buffer_size=1 << 20))
