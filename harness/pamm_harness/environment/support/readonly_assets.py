import atexit
import functools
import inspect
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET


def install(root):
    from robocasa.models.objects.objects import MJCFObject

    if getattr(MJCFObject.__init__, '_pamm_readonly_patch', False):
        return
    original = MJCFObject.__init__
    signature = inspect.signature(original)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    workspace = tempfile.TemporaryDirectory(prefix='mjcf-', dir=root)
    atexit.register(workspace.cleanup)

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        source = Path(bound.arguments['mjcf_path']).resolve()
        with tempfile.TemporaryDirectory(dir=workspace.name) as directory:
            tree = ET.parse(source)
            compiler = tree.getroot().find('compiler')
            for element in tree.iter():
                filename = element.get('file')
                if not filename or Path(filename).is_absolute():
                    continue
                subdirectory = ''
                if compiler is not None and element.tag in ('mesh', 'texture'):
                    subdirectory = compiler.get('meshdir' if element.tag == 'mesh' else 'texturedir', '')
                element.set('file', str((source.parent / subdirectory / filename).resolve()))
            if compiler is not None:
                compiler.attrib.pop('meshdir', None)
                compiler.attrib.pop('texturedir', None)
            destination = Path(directory) / 'model.xml'
            tree.write(destination, encoding='utf-8')
            bound.arguments['mjcf_path'] = str(destination)
            original(*bound.args, **bound.kwargs)
            self.mjcf_path = str(source)

    initialize._pamm_readonly_patch = True
    MJCFObject.__init__ = initialize
