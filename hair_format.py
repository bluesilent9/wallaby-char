"""Read declarative hairstyle packages from the shipped and user libraries."""
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

BUILTIN_HAIR = Path(__file__).with_name('hairstyles')
log = logging.getLogger(__name__)
PROPERTIES={'length','back','fringe','wave','tie','bun','turn','angle','layers',
            'coil','sweep','part','lift','stubble'}


def icon_paths(values):
    if not isinstance(values,list) or len(values)>36:
        raise ValueError('invalid icon paths')
    if any(not isinstance(path,list) or len(path)!=8 or
           any(type(value) not in (int,float) or not -8<=value<=70 for value in path)
           for path in values):
        raise ValueError('invalid icon curve')
    return tuple(tuple(path) for path in values)


@dataclass(frozen=True)
class Hairstyle:
    id: str
    name: str
    tags: tuple[str,...]
    version: int
    format_version: int
    sexes: tuple[str,...]
    recipe: str
    scalp_density: float
    part_offset: float | None
    part_width: float
    property_key: str
    property_label: str
    default: int
    icon: tuple
    adjust_icon: tuple

    @property
    def tooltip(self):
        return (f'{self.name}\nID: {self.id}\nTags: {", ".join(self.tags)}'
                f'\nHairstyle version: {self.version}\nFormat version: {self.format_version}')


def load_hairstyles(recipes, extra=None):
    items={}
    for directory in (BUILTIN_HAIR,extra):
        if directory is None:
            continue
        for path in sorted(directory.glob('*.hair')):
            try:
                with path.open(encoding='utf-8') as source:
                    data=json.load(source)
                recipe=data['content']['recipe']
                density=data['content']['scalp_density']
                part=data['content']['part_offset']
                width=data['content']['part_width']
                prop=data['content'].get('property',{'key':'stubble' if recipe=='bald' else 'length',
                                          'label':'Scalp stubble' if recipe=='bald' else 'Overall length',
                                          'default':0 if recipe=='bald' else 50})
                icon=icon_paths(data['content'].get('icon',[]))
                adjust_icon=icon_paths(data['content'].get('adjust_icon',[]))
                if (prop['key'] not in PROPERTIES or not isinstance(prop['label'],str)
                        or not prop['label'].strip() or type(prop['default']) is not int
                        or not 0<=prop['default']<=100):
                    raise ValueError('invalid adjustable property')
                tags=data['tags']
                sexes=data['sexes']
                if (not re.fullmatch(r'[0-9a-f]{32}',data['id'])
                        or type(data['version']) is not int or data['version']<1
                        or type(data['format_version']) is not int
                        or not isinstance(data['name'],str) or not data['name'].strip()
                        or not isinstance(tags,list) or not all(isinstance(tag,str) for tag in tags)
                        or not isinstance(sexes,list) or not sexes or set(sexes)-{'female','male'}
                        or recipe not in recipes or not 0<=density<=1
                        or (part is not None and not -.7<=part<=.7) or not .006<=width<=.12):
                    raise ValueError('invalid hairstyle fields')
                entry=Hairstyle(data['id'],data['name'],tuple(tags),data['version'],
                                data['format_version'],tuple(sexes),recipe,density,part,width,
                                prop['key'],prop['label'],prop['default'],icon,adjust_icon)
            except (OSError,ValueError,TypeError,KeyError) as error:
                log.warning('Skipping hairstyle %s: %s',path,error)
                continue
            older=items.get(entry.id)
            if older is None or entry.version>older.version:
                items[entry.id]=entry
    return tuple(items.values())
