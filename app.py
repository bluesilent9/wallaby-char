#!/usr/bin/python3
"""Wallaby Char desktop application."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import json
import random
import shutil
import subprocess
import tempfile
import threading

import cairo
import gi
gi.require_version('Gtk','3.0')
gi.require_version('Gdk','3.0')
gi.require_version('GdkPixbuf','2.0')
from gi.repository import Gtk, Gdk, GdkPixbuf, GLib
import numpy as np
from engine import ASSETS, Config, LIMITS, PALETTE, PROFILES, draft_skeleton, feasible, generate, masses
from viewport import Viewport, vertex_data, brush_hit, brush_ring
from hair import DEFAULT_COLOUR, Groom, HairFinish, ScalpBake, SkinContact, draw_style_icon, growth_map, hair_colour, styles, scalp_region, BUILTIN_STYLES
from skin import DEFAULT_TONE, FEATURES, Stamp, natural_colour, complexion, bake_skin, preview_tile
from eyes import COLOURS as EYE_COLOURS, material_coordinates, eye_atlas
from colorsys import rgb_to_hsv, hsv_to_rgb
from tissue_widget import DragSlider, TissuePreview
from motion import GAITS, GAIT_KEYS, LABELS, POSES, MotionRig, gait_period

VERSION = Path(__file__).with_name("VERSION").read_text(encoding="ascii").strip()

STYLES=b"""
window { background: #131920; }
label, headerbar label { color:#e4ecf4; }
button, combobox button { color:#e4ecf4; background:#293749; border-color:#45556a; }
button:hover:not(:disabled), combobox button:hover:not(:disabled) { background:#3b5267; border-color:#7993aa; }
button:checked:hover:not(:disabled), button.motion-tile:checked:hover:not(:disabled),
.view-select button:checked:hover:not(:disabled) { background:#43796c; border-color:#8de3c4; }
button.suggested-action:hover:not(:disabled) { background:#398d72; }
button.close-styles:hover:not(:disabled) { background:#ab5362; }
button:disabled label { color:#8997a7; }
menu label { color:#222a34; }
scale trough { background:#404d5e; border-color:#404d5e; }
scale highlight { background:#6cc9aa; border-color:#6cc9aa; }
progressbar trough { background:#334256; border-color:#334256; }
progressbar progress { background:#6cc9aa; border-color:#6cc9aa; }
headerbar { background: #1b2530; color: #eef4fa; border-color:#253140; }
.panel { background:#1b2530; padding:18px; }
.anatomy-selector { padding:18px; }
.sidebar { background:#1b2530; border:1px solid #455568; border-radius:9px; }
.sidebar-title { padding:6px 10px; font-weight:bold; }
button.sidebar-direction { background:#23303f; padding:0; min-width:27px; min-height:54px; color:#718093; }
button.sidebar-direction:hover { background:#394e64; color:#eef7ff; }
button.sidebar-direction:disabled { opacity:.38; }
button.sidebar-previous { border-radius:40px 0 0 40px; }
button.sidebar-next { border-radius:0 40px 40px 0; }
button.sidebar-move, button.sidebar-move:hover { padding:4px; background:#23303f; border-color:transparent; }
button.close-styles { background:#8c3e4c; color:#fff; }
.sidebar-grip { background:#334052; border-radius:7px; }
.sidebar scrollbar.vertical { background:#26333f; border:0; }
.sidebar scrollbar.vertical trough { background:#202d38; border:0; border-radius:7px; }
.sidebar scrollbar.vertical slider { background:#518e7e; border:1px solid #68b39e; border-radius:7px; min-width:8px; min-height:26px; }
.sidebar scrollbar.vertical slider:hover, .sidebar scrollbar.vertical slider:active { background:#6cc9aa; }
.viewport { background:#131820; }
.build-version { padding:3px 16px 5px; }
.build-version.menu-home { background:#000; }
.footer { background:#1b2530; padding:10px 16px; }
.muted { color:#a4b5c8; font-size: 0.91em; }
.section { font-weight: bold; }
.value { color:#bcefd9; font-weight:bold; }
button.stage { margin:4px 10px; padding:9px 12px; border-radius:6px; }
button.stage:checked { background:#335a55; border-color:#6cc9aa; }
button.stage:disabled { opacity:.65; }
button.window-control { border-radius:7px; padding:0; min-height:29px; min-width:29px; }
button.window-control:hover { background:#405a70; border-color:#7993aa; }
button.window-close:hover { background:#9b4556; border-color:#db8191; }
.profile-card { padding:7px; border-radius:6px; background:#222f3d; }
.units button { min-width:34px; min-height:24px; padding:3px 6px; }
.view-select button:checked, .view-select radiobutton:checked, button.motion-tile:checked { background:#335a55; border-color:#6cc9aa; }
.actions { background:#1b2530; padding:10px 18px 16px; }
button.suggested-action { background:#2a725d; color:#ffffff; }
.menu-home, headerbar.menu-header { background:#000; border-color:#000; }
headerbar.menu-header button.window-control { background:transparent; border-color:transparent; }
headerbar.menu-header button.window-control:hover { background:#293749; }
.menu-title { color:#f5f7f9; font-size:32px; font-weight:bold; }
button.menu-tile, button.menu-tile:hover, button.menu-tile:active {
    background:#000; border:none; box-shadow:none; padding:0;
}
button.menu-tile label { color:#bbc1c6; font-size:19px; font-weight:bold; padding-top:12px; }
button.menu-tile:hover label, button.menu-tile:focus label { color:#fff; }
popover.render-settings { background:#1b2530; }
tooltip, tooltip.background { background:#23303f; background-image:none; color:#e4ecf4; border:1px solid #45556a; }
tooltip label { color:#e4ecf4; background:transparent; }

"""

class MenuArtwork(Gtk.DrawingArea):
    def __init__(self,key):
        super().__init__(width_request=130,height_request=186)
        self.set_vexpand(True)
        self.color=GdkPixbuf.Pixbuf.new_from_file(str(ASSETS/f'menu-{key}.png'))
        self.gray=self.color.copy()
        self.color.saturate_and_pixelate(self.gray,0.,False)
        self.highlighted=False
        self.connect('draw',self.draw_art)

    def draw_art(self,_area,context):
        width,height=self.get_allocated_width(),self.get_allocated_height()
        scale=min(width/self.color.get_width(),height/self.color.get_height(),1.3)
        context.translate((width-scale*self.color.get_width())/2,
                          height-scale*self.color.get_height())
        context.scale(scale,scale)
        Gdk.cairo_set_source_pixbuf(context,self.color if self.highlighted else self.gray,0,0)
        context.get_source().set_filter(cairo.FILTER_BILINEAR)
        context.paint()
        return False


class Builder(Gtk.Window):
    def __init__(self):
        super().__init__(title='Wallaby Char')
        self.set_default_size(1150,790)
        self.connect('destroy',self.close)
        self.connect('key-press-event',self.camera_keys)
        self.config=Config()
        self.sex_selected=False
        self.draft_config=None
        self.lock=False
        self.busy=False
        self.generation=None
        self.model=None
        self.model_config=None
        self.process=None
        self.job=None
        self.preview_job=None
        self.quick_preview=None
        self.drag=None
        self.drag_moved=False
        self.motion=None
        self.hair_growth=None
        self.hair_job=None
        self.hair_adjustment=None
        self.hair_adjust_idle=None
        self.hair_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='Wallaby hair')
        self.hair_colour=hair_colour(DEFAULT_COLOUR)
        self.hair_colour_state=(False,DEFAULT_COLOUR,75,65)
        self.hair_colour_lock=False
        self.hair_colour_menu=False
        self.hair_preview_active=False
        self.hair_applied=None
        self.hair_draft_value=None
        self.hair_applied_value=None
        self.groom=None
        self.hair_layers=[]
        self.eye_job=None
        self.eye_choice=None
        self.eye_colour_lock=False
        self.eye_image=None
        self.eye_generated=False
        self.skin_job=None
        self.skin_stamps=[]
        self.skin_detail=None
        self.skin_rest=None
        self.skin_preview=None
        self.skin_generated=False
        self.skin_lock=False
        self.paint_tool=None
        self.brush_size=10
        self.paint_last=None
        self.brush_idle=None
        self.brush_pointer=None
        self.motion_key='tpose'
        self.motion_timer=None
        self.motion_vertices=None
        self.motion_clock=None
        self.motion_clip=None
        self.motion_job=None
        self.motion_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='Wallaby motion')
        self.temp=tempfile.TemporaryDirectory(prefix='wallaby-char-')
        self.view=Viewport()
        self.opengl_error=False
        self.scales={}
        provider=Gtk.CssProvider()
        provider.load_from_data(STYLES)
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(),provider,Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        root=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=0)
        self.pages=Gtk.Stack()
        shell=Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.add(shell)
        shell.pack_start(self.pages,True,True,0)
        self.version_label=self.label(f'Version {VERSION}','muted')
        self.version_label.get_style_context().add_class('build-version')
        self.version_label.set_xalign(1)
        shell.pack_end(self.version_label,False,False,0)
        self.pages.connect('notify::visible-child-name',self.update_version_style)
        self.pages.add_named(root,'editor')
        self.preferences=Path(GLib.get_user_config_dir())/'wallaby-char'/'settings.json'
        legacy=self.preferences.parent.parent/'wallaby-character-builder'/'settings.json'
        if not self.preferences.exists() and legacy.is_file():
            try:
                self.preferences.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(legacy,self.preferences)
            except OSError:
                pass
        self.view_mode=self.read_view_mode()
        values=self.read_preferences().get('hair_properties',{})
        self.hair_values={key:value for key,value in values.items()
                          if type(value) is int and 0<=value<=100} if isinstance(values,dict) else {}
        header=Gtk.HeaderBar(title=' ',show_close_button=False)
        self.header=header
        self.set_titlebar(header)
        controls=Gtk.Box(spacing=4)
        for kind,title,action in (('minimise','Minimise',self.iconify),
                                  ('maximise','Maximise',self.toggle_maximise),
                                  ('close','Close',self.destroy)):
            button=self.icon_button(kind,title,lambda _,fn=action:fn())
            button.get_style_context().add_class('window-control')
            if kind=='close':
                button.get_style_context().add_class('window-close')
            if kind=='maximise':
                self.maximise_button=button
            controls.pack_start(button,False,False,0)
        self.connect('window-state-event',self.window_state_changed)
        header.pack_end(controls)
        self.export=Gtk.Button(label='Export .blend')
        self.export.set_sensitive(False)
        self.export.connect('clicked',self.choose_export)
        self.export.set_no_show_all(True)
        header.pack_end(self.export)
        self.home_button=Gtk.Button(label='Main Menu',no_show_all=True)
        self.home_button.connect('clicked',self.show_main_menu)
        header.pack_start(self.home_button)
        right=Gtk.Overlay()
        self.editor_overlay=right
        root.pack_start(right,True,True,0)
        self.sidebar_scroll=scroll=Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER,Gtk.PolicyType.AUTOMATIC)
        scroll.set_overlay_scrolling(False)
        self.stage_titles={}
        self.stage_contents={}
        self.stage_key='anatomy'
        self.stage_available={'anatomy'}
        self.hair_menu=False
        self.distribution_kind=None
        self.distribution_config=None
        self.hair_selected=None
        self.sidebar_geometry=self.load_sidebar_geometry()
        self.sidebar_drag=None
        self.sidebar_layout_pending=False
        self.sidebar_stack=Gtk.Stack(vhomogeneous=False)
        scroll.add(self.sidebar_stack)
        anatomy_body=Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.hair_panel=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=9)
        self.hair_panel.get_style_context().add_class('panel')
        colour_panel=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=8,border_width=12)
        colour_panel.pack_start(self.editor_actions(lambda:self.close_hair_colour(True),
                                                   lambda:self.close_hair_colour(False),'Generate'),False,False,0)
        colour_panel.pack_start(self.label('Hair colour','section'),False,False,0)
        self.hair_tone=Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL,0,7,.01)
        self.hair_tone.set_draw_value(False)
        self.hair_tone.set_value(DEFAULT_COLOUR)
        colour_panel.pack_start(self.hair_tone,False,False,0)
        self.hair_swatch=Gtk.DrawingArea(height_request=12)
        self.hair_swatch.connect('draw',self.draw_hair_swatch)
        colour_panel.pack_start(self.hair_swatch,False,False,0)
        self.hair_custom=Gtk.CheckButton(label='Custom colours')
        colour_panel.pack_start(self.hair_custom,False,False,0)
        self.hair_channels=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=3,no_show_all=True)
        self.hair_saturation=self.hair_channel('Saturation',75)
        self.hair_value=self.hair_channel('Brightness',65)
        colour_panel.pack_start(self.hair_channels,False,False,0)
        self.hair_tone.connect('value-changed',self.update_hair_colour)
        self.hair_tone.connect('scroll-event',self.scroll_sidebar)
        self.hair_custom.connect('toggled',self.change_hair_palette)
        self.sidebar_stack.add_named(colour_panel,'hair-colour')
        self.hair_picker=Gtk.Button(label='Hairstyles')
        self.hair_picker.connect('clicked',self.open_hairstyles)
        self.hair_panel.pack_start(self.hair_picker,False,False,0)
        self.hair_colour_picker=Gtk.Button(label='Hair Colour')
        self.hair_colour_picker.set_sensitive(False)
        self.hair_colour_picker.connect('clicked',self.open_hair_colour)
        self.hair_panel.pack_start(self.hair_colour_picker,False,False,0)
        picker=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=8,border_width=12)
        buttons=self.editor_actions(lambda:self.close_hairstyles(True),lambda:self.close_hairstyles(False),'Generate')
        picker.pack_start(buttons,False,False,0)
        self.hair_filter=Gtk.SearchEntry(placeholder_text='Filter hairstyles')
        self.hair_filter.connect('changed',lambda *_:self.populate_hairstyles())
        picker.pack_start(self.hair_filter,False,False,0)
        self.hair_grid=Gtk.Grid(column_spacing=6,row_spacing=6,column_homogeneous=True)
        picker.pack_start(self.hair_grid,False,False,0)
        self.sidebar_stack.add_named(picker,'hairstyles')
        self.hair_buttons={}
        self.skin_panel=self.create_skin_panel()
        self.eye_panel=self.create_eye_panel()
        self.motion_panel=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=9)
        self.motion_panel.get_style_context().add_class('panel')
        for key,title,content in (
                ('anatomy','Stage 1: Anatomy',anatomy_body),('skin','Stage 2: Skin',self.skin_panel),
                ('hair','Stage 3: Hair',self.hair_panel),('eyes','Stage 4: Eyes',self.eye_panel),
                ('poses','Stage 7: Poses',self.motion_panel)):
            self.stage_titles[key]=title
            if content is None:
                content=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,border_width=12)
                content.pack_start(self.label('Coming later','muted'),False,False,0)
            self.stage_contents[key]=content
            self.sidebar_stack.add_named(content,key)
        self.sidebar_stack.set_visible_child_name('anatomy')
        self.motion_buttons={}
        self.build_motion_panel()
        self.unselected_sex=Gtk.RadioButton()
        self.sex_row,self.sex_buttons=self.radio_row((('male','Male'),('female','Female')),
                                                    self.unselected_sex)
        for sex,button in self.sex_buttons.items():
            button.connect('toggled',self.change_sex,sex)
        self.sex_row.get_style_context().add_class('anatomy-selector')
        anatomy_body.pack_start(self.sex_row,False,False,0)
        self.options=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=7)
        self.options.set_no_show_all(True)
        self.options.get_style_context().add_class('panel')

        self.heading('BMI','bmi')
        self.add_scale('bmi')
        self.distribution_panels={}
        for kind,title in (('bone','Bone Size'),('fat','Fat Distribution'),('muscle','Muscle Distribution')):
            button=Gtk.Button(label=title)
            button.connect('clicked',lambda _,name=kind:self.open_distribution(name))
            self.options.pack_start(button,False,False,0)
            panel=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=8,border_width=10)
            actions=self.editor_actions(lambda:self.close_distribution(True),lambda:self.close_distribution(False))
            panel.pack_start(actions,False,False,0)
            preview=TissuePreview(kind,lambda:self.distribution_config,self.change_distribution,self.max_cup)
            panel.pack_start(preview,False,False,0)
            self.sidebar_stack.add_named(panel,f'{kind}-distribution')
            self.distribution_panels[kind]=(panel,preview)
        fat_panel=self.distribution_panels['fat'][0]
        self.female=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=7,no_show_all=True)
        fat_panel.pack_start(self.female,False,False,0)
        self.heading('Breast fullness','fullness',self.female)
        scale=self.add_scale('fullness',self.female)
        scale.set_tooltip_text('1× is the nominal natural young-adult preset.')
        self.heading('Breast skin stretch','skin_stretch',self.female)
        self.add_scale('skin_stretch',self.female).set_tooltip_text(
            'Higher values let tissue settle lower, especially at larger volumes.')
        self.heading('Breast side profile',parent=self.female)
        profiles=Gtk.Box(spacing=8)
        self.female.pack_start(profiles,False,False,0)
        previous=self.icon_button('previous','Previous breast profile',lambda _:self.step_profile(-1))
        profiles.pack_start(previous,False,False,0)
        card=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=4)
        card.get_style_context().add_class('profile-card')
        self.profile_icon=Gtk.DrawingArea()
        self.profile_icon.set_size_request(60,34)
        self.profile_icon.connect('draw',self.draw_profile)
        card.pack_start(self.profile_icon,False,False,0)
        self.profile_name=Gtk.Label()
        card.pack_start(self.profile_name,False,False,0)
        profiles.pack_start(card,True,True,0)
        following=self.icon_button('next','Next breast profile',lambda _:self.step_profile(1))
        profiles.pack_end(following,False,False,0)
        self.heading('Height')
        row=Gtk.Box(spacing=8)
        self.options.pack_start(row,False,False,0)
        self.height_unit='cm'
        units,self.unit_buttons=self.radio_row((('cm','cm'),('imperial','ft/in')))
        units.get_style_context().add_class('units')
        for unit,button in self.unit_buttons.items():
            button.connect('toggled',self.change_unit,unit)
        row.pack_start(units,False,False,0)
        self.height_readout=self.label('','value')
        row.pack_end(self.height_readout,False,False,0)
        self.add_scale('height')
        muscle_panel=self.distribution_panels['muscle'][0]
        self.heading('Muscle multiplier','muscle',muscle_panel)
        self.add_scale('muscle',muscle_panel)
        self.defaults=Gtk.Button(label='Defaults')
        self.defaults.connect('clicked',self.reset_defaults)
        self.options.pack_start(self.defaults,False,False,0)
        self.measure=self.label('','muted')
        self.measure.set_line_wrap(True)
        self.options.pack_start(self.measure,False,False,0)
        self.actions=actions=Gtk.Box(spacing=8)
        actions.get_style_context().add_class('actions')
        actions.set_no_show_all(True)
        anatomy_body.pack_start(self.options,False,False,0)
        anatomy_body.pack_start(actions,False,False,0)
        self.build=Gtk.Button(label='Build')
        self.build.set_sensitive(False)
        self.build.get_style_context().add_class('suggested-action')
        self.build.connect('clicked',self.start_build)
        actions.pack_start(self.build,True,True,0)
        self.cancel=Gtk.Button(label='Cancel')
        self.cancel.set_sensitive(False)
        self.cancel.connect('clicked',self.cancel_build)
        actions.pack_start(self.cancel,False,False,0)

        self.stack=Gtk.Stack()
        self.viewport_input=Gtk.EventBox(visible_window=False,above_child=True)
        self.viewport_input.add(self.stack)
        right.add(self.viewport_input)
        self.gl=Gtk.GLArea()
        self.gl.set_required_version(3,3)
        self.gl.set_has_depth_buffer(True)
        self.gl.set_auto_render(False)
        self.gl.get_style_context().add_class('viewport')
        self.gl.connect('render',self.draw)
        self.stack.add_named(self.gl,'gl')
        box=Gtk.EventBox()
        box.get_style_context().add_class('viewport')
        self.image=Gtk.Image()
        box.add(self.image)
        self.stack.add_named(box,'preview')
        for target in (self.viewport_input,self.gl,box):
            target.add_events(Gdk.EventMask.BUTTON_PRESS_MASK|Gdk.EventMask.BUTTON_RELEASE_MASK|
                              Gdk.EventMask.POINTER_MOTION_MASK|Gdk.EventMask.SCROLL_MASK|
                              Gdk.EventMask.SMOOTH_SCROLL_MASK|Gdk.EventMask.LEAVE_NOTIFY_MASK)
            target.connect('button-press-event',self.mouse_down)
            target.connect('button-release-event',self.mouse_up)
            target.connect('motion-notify-event',self.mouse_move)
            target.connect('scroll-event',self.mouse_scroll)
            target.connect('leave-notify-event',self.leave_brush)
        self.empty=self.label('Configure a character and select Build.','muted')
        self.empty.set_halign(Gtk.Align.CENTER)
        self.empty.set_valign(Gtk.Align.CENTER)
        right.add_overlay(self.empty)
        right.set_overlay_pass_through(self.empty,True)
        self.create_sidebar(right)
        self.viewport_settings=self.icon_button('settings','Render settings',self.open_settings)
        self.viewport_settings.set_halign(Gtk.Align.END)
        self.viewport_settings.set_valign(Gtk.Align.START)
        self.viewport_settings.set_margin_top(12)
        self.viewport_settings.set_margin_end(12)
        right.add_overlay(self.viewport_settings)
        right.connect('size-allocate',self.sidebar_viewport_resized)
        self.sidebar_title.set_text(self.stage_titles[self.stage_key])
        self.set_motion_stages(False)

        footer=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=6)
        footer.get_style_context().add_class('footer')
        root.pack_end(footer,False,False,0)
        self.status=self.label('Ready','muted')
        self.progress=Gtk.ProgressBar(show_text=True)
        self.progress.set_text('0%')
        footer.pack_start(self.status,False,False,0)
        footer.pack_start(self.progress,False,False,0)
        for child in self.motion_panel.get_children():
            child.show_all()
        self.refresh()
        self.build_main_menu()
        self.show_main_menu()

    def update_version_style(self,*_):
        style=self.version_label.get_style_context()
        if self.pages.get_visible_child_name()=='menu':
            style.add_class('menu-home')
        else:
            style.remove_class('menu-home')

    def read_view_mode(self):
        try:
            mode=json.loads(self.preferences.read_text()).get('view_mode')
        except (OSError,ValueError,AttributeError):
            mode=None
        return 'path' if mode=='path' else 'simple'

    def build_main_menu(self):
        menu=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=28)
        menu.get_style_context().add_class('menu-home')
        title=Gtk.Label(label='Wallaby Char',margin_top=28)
        title.get_style_context().add_class('menu-title')
        menu.pack_start(title,False,False,0)
        tiles=Gtk.Box(spacing=22,homogeneous=True,margin_start=26,margin_end=26,margin_bottom=76)
        menu.pack_start(tiles,True,True,0)
        self.pages.add_named(menu,'menu')
        self.menu_buttons={}
        for key,label in (('generate','Generate Character'),('load','Load Character'),('settings','Settings')):
            tile=Gtk.Button()
            tile.get_style_context().add_class('menu-tile')
            tile.get_accessible().set_name(label)
            artwork=MenuArtwork(key)
            content=Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
            content.pack_start(artwork,True,True,0)
            content.pack_start(Gtk.Label(label=label),False,False,0)
            tile.add(content)
            tile.connect('state-flags-changed',self.update_menu_artwork,artwork)
            tiles.pack_start(tile,True,True,0)
            self.menu_buttons[key]=tile
        self.menu_buttons['generate'].connect('clicked',self.open_editor)
        settings=self.menu_buttons['settings']
        self.settings_popover=Gtk.Popover.new(settings)
        self.settings_popover.get_style_context().add_class('render-settings')
        self.settings_popover.set_position(Gtk.PositionType.TOP)
        self.settings_popover.connect('closed',self.save_view_mode)
        row,self.mode_buttons=self.radio_row((('simple','Simple View'),('path','Path Tracing')))
        row.set_border_width(12)
        self.settings_popover.add(row)
        row.show_all()
        settings.connect('clicked',self.open_settings)
        menu.show_all()

    @staticmethod
    def update_menu_artwork(tile,_before,artwork):
        artwork.highlighted=bool(tile.get_state_flags() & Gtk.StateFlags.PRELIGHT)
        artwork.queue_draw()

    def open_settings(self,button):
        self.settings_popover.set_relative_to(button)
        self.settings_popover.set_position(Gtk.PositionType.BOTTOM if button is self.viewport_settings else Gtk.PositionType.TOP)
        self.mode_buttons[self.view_mode].set_active(True)
        anchor=Gdk.Rectangle()
        anchor.x=button.get_allocated_width()//2
        anchor.y=button.get_allocated_height()//2
        anchor.width=1
        anchor.height=1
        self.settings_popover.set_pointing_to(anchor)
        self.settings_popover.popup()

    def save_view_mode(self,_popover):
        mode='path' if self.mode_buttons['path'].get_active() else 'simple'
        try:
            self.preferences.parent.mkdir(parents=True,exist_ok=True)
            self.write_preferences(view_mode=mode)
        except (OSError,GLib.Error) as error:
            dialog=Gtk.MessageDialog(transient_for=self,modal=True,message_type=Gtk.MessageType.ERROR,
                                     buttons=Gtk.ButtonsType.OK,text='Could not save render settings.')
            dialog.format_secondary_text(str(error))
            dialog.connect('response',lambda widget,_:widget.destroy())
            dialog.show()
            return
        self.set_view_mode(mode)

    def set_view_mode(self,mode):
        self.view_mode=mode
        if mode=='simple':
            self.stack.set_visible_child_name('gl')
            self.invalidate_preview()
        else:
            self.queue_preview()

    def show_main_menu(self,_button=None):
        if self.busy or (self.job and self.job['mode']=='export'):
            return
        self.finish_hair_adjustment(False)
        self.close_hairstyles(False)
        self.close_hair_colour(False)
        self.paint_buttons[None].set_active(True)
        self.leave_brush()
        self.close_distribution(False)
        self.pages.set_visible_child_name('menu')
        self.invalidate_preview()
        self.export.hide()
        self.home_button.hide()
        self.header.set_title(' ')
        self.header.get_style_context().add_class('menu-header')
        self.set_focus(None)

    def open_editor(self,_button):
        if not self.sex_selected:
            self.show_stage_panel('anatomy')
        self.pages.set_visible_child_name('editor')
        self.header.set_title('Wallaby Char')
        self.header.get_style_context().remove_class('menu-header')
        self.export.show()
        self.home_button.show()
        self.queue_preview()

    @staticmethod
    def label(text, style=None):
        label=Gtk.Label(label=text,xalign=0)
        if style:
            label.get_style_context().add_class(style)
        return label

    @staticmethod
    def radio_row(choices,group=None):
        row=Gtk.Box(homogeneous=True)
        row.get_style_context().add_class('linked')
        row.get_style_context().add_class('view-select')
        buttons={}
        for key,label in choices:
            button=Gtk.RadioButton.new_with_label_from_widget(group,label)
            button.set_mode(False)
            row.pack_start(button,True,True,0)
            buttons[key]=group=button
        return row,buttons

    def heading(self,text,name=None,parent=None):
        row=Gtk.Box()
        row.pack_start(self.label(text,'section'),True,True,0)
        if name:
            value=self.label('','value')
            setattr(self,name+'_label',value)
            row.pack_end(value,False,False,0)
        (parent or self.options).pack_start(row,False,False,0)

    def icon_button(self,kind,title,action):
        button=Gtk.Button(tooltip_text=title)
        button.get_accessible().set_name(title)
        icon=Gtk.DrawingArea()
        icon.set_size_request(18,18)
        icon.connect('draw',self.draw_control_icon,kind)
        button.add(icon)
        button.connect('clicked',action)
        return button

    def draw_control_icon(self,widget,cr,kind):
        cr.translate(widget.get_allocated_width()/2-9,widget.get_allocated_height()/2-9)
        cr.set_source_rgb(.84,.92,.97)
        cr.set_line_width(1.55)
        cr.set_line_cap(1)
        if kind in ('previous','next') and widget.get_parent().get_style_context().has_class('sidebar-direction'):
            hovered=widget.get_parent().get_state_flags()&Gtk.StateFlags.PRELIGHT
            cr.set_source_rgb(*((.84,.92,.97) if hovered else (.52,.62,.72)))
        if kind=='move':
            for x,y in ((1,0),(-1,0),(0,1),(0,-1)):
                cr.move_to(9,9)
                cr.line_to(9+x*6,9+y*6)
                cr.move_to(9+x*3-y*2,9+y*3+x*2)
                cr.line_to(9+x*6,9+y*6)
                cr.line_to(9+x*3+y*2,9+y*3-x*2)
        elif kind=='settings':
            for cx,cy,r in ((7,7,4.0),(12.5,12.5,2.8)):
                cr.arc(cx,cy,r,0,2*np.pi)
                cr.stroke()
                for angle in np.arange(8)*np.pi/4:
                    cr.move_to(cx+r*np.cos(angle),cy+r*np.sin(angle))
                    cr.line_to(cx+(r+1.8)*np.cos(angle),cy+(r+1.8)*np.sin(angle))
                cr.stroke()
                cr.arc(cx,cy,r*.30,0,2*np.pi)
                cr.stroke()
        elif kind=='close':
            for x in (5,13):
                cr.move_to(x,5)
                cr.line_to(18-x,13)
        elif kind=='minimise':
            cr.move_to(4.5,11.5)
            cr.line_to(13.5,11.5)
        elif kind=='maximise':
            if self.is_maximized():
                cr.move_to(7,5)
                cr.line_to(13,5)
                cr.line_to(13,11)
                cr.rectangle(4.5,7.5,6,6)
            else:
                cr.rectangle(4.5,4.5,9,9)
        else:
            sign=-1 if kind=='previous' else 1
            cr.move_to(9-2.5*sign,4.5)
            cr.line_to(9+2.5*sign,9)
            cr.line_to(9-2.5*sign,13.5)
        cr.stroke()
        return False

    def toggle_maximise(self):
        if self.is_maximized():
            self.unmaximize()
        else:
            self.maximize()

    def window_state_changed(self,_widget,_event):
        label='Restore' if self.is_maximized() else 'Maximise'
        self.maximise_button.set_tooltip_text(label)
        self.maximise_button.get_accessible().set_name(label)
        self.maximise_button.queue_draw()
        return False

    def read_preferences(self):
        try:
            value=json.loads(self.preferences.read_text())
            return value if isinstance(value,dict) else {}
        except (OSError,ValueError):
            return {}

    def write_preferences(self,**updates):
        settings=self.read_preferences()
        settings.update(updates)
        self.preferences.parent.mkdir(parents=True,exist_ok=True)
        GLib.file_set_contents(str(self.preferences),json.dumps(settings).encode())

    def load_sidebar_geometry(self):
        # The old layout stored the allocation from a hidden child.
        stored=self.read_preferences().get('sidebar_geometry')
        if isinstance(stored,list) and len(stored)==3 and all(type(x) is int for x in stored):
            return tuple(stored)
        return None

    def update_surface_material(self):
        mask=self.skin_rest[:,3] if self.skin_rest is not None and self.skin_rest.shape[1]==4 else None
        tile=self.skin_detail
        if tile is None and mask is not None and mask.any():
            tile=preview_tile()
        self.view.set_skin(self.model.skin,self.skin_rest,tile,fine=self.skin_generated)
        self.view.set_eyes(self.model.material_coordinates,self.eye_image)

    def create_eye_panel(self):
        box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=8,border_width=10)
        box.get_style_context().add_class('panel')
        grid=Gtk.Grid(column_spacing=6,row_spacing=6,column_homogeneous=True)
        self.eye_buttons={}
        group=None
        for index,(key,(title,_colour)) in enumerate(EYE_COLOURS.items()):
            button=Gtk.RadioButton.new_from_widget(group)
            if group is None:
                group=button
            button.set_mode(False)
            button.get_style_context().add_class('motion-tile')
            tile=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=4)
            icon=Gtk.DrawingArea(height_request=62)
            atlas=eye_atlas(key,True,size=128)
            cropped=np.ascontiguousarray(atlas[13:115,13:115])
            pixbuf=GdkPixbuf.Pixbuf.new_from_bytes(GLib.Bytes.new(cropped.tobytes()),
                GdkPixbuf.Colorspace.RGB,True,8,102,102,102*4)
            icon.connect('draw',self.draw_eye_icon,pixbuf.scale_simple(46,46,GdkPixbuf.InterpType.BILINEAR))
            tile.pack_start(icon,False,False,0)
            tile.pack_start(Gtk.Label(label=title),False,False,0)
            button.add(tile)
            button.connect('toggled',self.select_eyes,key)
            grid.attach(button,index%2,index//2,1,1)
            self.eye_buttons[key]=button
        box.pack_start(grid,False,False,0)
        self.eye_grid=grid
        self.eye_custom=Gtk.CheckButton(label='All colours')
        self.eye_custom.connect('toggled',self.change_eye_palette)
        box.pack_start(self.eye_custom,False,False,0)
        self.eye_channels=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=4,no_show_all=True)
        for name,attribute,maximum,value in (('Hue','eye_hue',360,0),('Saturation','eye_saturation',100,50),('Brightness','eye_value',100,50)):
            self.eye_channels.pack_start(self.label(name,'muted'),False,False,0)
            slider=Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL,0,maximum,1)
            slider.set_value(value)
            slider.set_draw_value(False)
            slider.connect('value-changed',self.change_eye_colour)
            slider.connect('scroll-event',self.scroll_sidebar)
            self.eye_channels.pack_start(slider,False,False,0)
            setattr(self,attribute,slider)
        self.eye_swatch=Gtk.DrawingArea(height_request=18)
        self.eye_swatch.connect('draw',self.draw_eye_swatch)
        self.eye_channels.pack_start(self.eye_swatch,False,False,0)
        box.pack_start(self.eye_channels,False,False,0)
        self.generate_eyes_button=Gtk.Button(label='Generate eyes')
        self.generate_eyes_button.get_style_context().add_class('suggested-action')
        self.generate_eyes_button.set_sensitive(False)
        self.generate_eyes_button.connect('clicked',self.start_eyes)
        box.pack_start(self.generate_eyes_button,False,False,0)
        return box

    @staticmethod
    def draw_eye_icon(widget,cr,pixbuf):
        cr.translate(widget.get_allocated_width()/2,31)
        cr.set_line_width(2)
        if pixbuf is None:
            cr.set_source_rgb(.82,.91,.96)
            cr.arc(0,0,19,0,2*np.pi)
            cr.stroke()
            cr.move_to(-13,-13)
            cr.line_to(13,13)
            cr.stroke()
        else:
            cr.save()
            cr.arc(0,0,23,0,2*np.pi)
            cr.clip()
            Gdk.cairo_set_source_pixbuf(cr,pixbuf,-23,-23)
            cr.paint()
            cr.restore()
            cr.set_source_rgba(1,1,1,.85)
            cr.arc(-3,-5,2,0,2*np.pi)
            cr.fill()
        return False

    def cancel_eyes(self):
        if self.eye_job is not None:
            self.eye_job.set()
            self.eye_job=None
            self.generate_eyes_button.set_sensitive(self.eye_choice is not None)

    def chosen_eye_colour(self):
        if self.eye_custom.get_active():
            return hsv_to_rgb(self.eye_hue.get_value()/360,self.eye_saturation.get_value()/100,
                              self.eye_value.get_value()/100)
        return EYE_COLOURS[self.eye_choice][1] if self.eye_choice else EYE_COLOURS['brown'][1]

    def draw_eye_swatch(self,_widget,context):
        context.set_source_rgb(*self.chosen_eye_colour())
        context.paint()
        return False

    def change_eye_palette(self,button):
        if self.eye_colour_lock:
            return
        self.eye_colour_lock=True
        custom=button.get_active()
        self.eye_grid.set_sensitive(not custom)
        if custom:
            hue,saturation,value=rgb_to_hsv(*EYE_COLOURS[self.eye_choice][1])
            self.eye_hue.set_value(hue*360)
            self.eye_saturation.set_value(saturation*100)
            self.eye_value.set_value(value*100)
            self.eye_channels.set_no_show_all(False)
            self.eye_channels.show_all()
        else:
            self.eye_channels.hide()
            self.eye_channels.set_no_show_all(True)
        self.eye_colour_lock=False
        self.change_eye_colour(button)

    def select_eyes(self,button,key):
        if not button.get_active() or self.model is None or self.eye_colour_lock:
            return
        self.eye_choice=key
        self.change_eye_colour(button)

    def change_eye_colour(self,_widget):
        if self.eye_colour_lock or self.model is None or self.eye_choice is None:
            return
        self.cancel_eyes()
        self.eye_generated=False
        custom=self.chosen_eye_colour() if self.eye_custom.get_active() else None
        self.eye_image=eye_atlas(self.eye_choice,custom=custom)
        self.eye_swatch.queue_draw()
        self.generate_eyes_button.set_sensitive(True)
        self.invalidate_preview()
        self.update_surface_material()
        self.stack.set_visible_child_name('gl')
        self.gl.queue_render()
        self.export.set_sensitive(self.can_export())

    def start_eyes(self,_button):
        if self.model is None or self.eye_choice is None or self.eye_job is not None:
            return
        job=threading.Event()
        self.eye_job=job
        model,key=self.model,self.eye_choice
        custom=self.chosen_eye_colour() if self.eye_custom.get_active() else None
        self.generate_eyes_button.set_sensitive(False)
        self.export.set_sensitive(False)
        self.invalidate_preview()
        self.set_status(10,'Generating iris, sclera and pupil')
        def worker():
            try:
                atlas=eye_atlas(key,True,custom=custom,seed=model.eye_seed)
                GLib.idle_add(self.eyes_complete,job,model,atlas,None)
            except Exception as error:
                GLib.idle_add(self.eyes_complete,job,model,None,str(error))
        threading.Thread(target=worker,daemon=True).start()

    def eyes_complete(self,job,model,atlas,error):
        if self.eye_job is not job or model is not self.model or job.is_set():
            return False
        self.eye_job=None
        self.generate_eyes_button.set_sensitive(True)
        if error:
            self.set_status(0,f'Eye generation failed · {error}')
        else:
            self.eye_image=atlas
            self.eye_generated=True
            self.update_surface_material()
            self.set_status(100,'Eye material ready')
            self.gl.queue_render()
            self.queue_preview()
        self.export.set_sensitive(self.can_export())
        return False

    def create_skin_panel(self):
        box=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=9,border_width=12)
        box.pack_start(self.label('Skin colour','section'),False,False,0)
        self.tone=Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL,0,100,1)
        self.tone.set_draw_value(False)
        self.tone.set_value(DEFAULT_TONE)
        self.tone.connect('value-changed',self.skin_changed)
        self.tone.connect('scroll-event',self.scroll_sidebar)
        box.pack_start(self.tone,False,False,0)
        self.skin_swatch=Gtk.DrawingArea(height_request=18)
        self.skin_swatch.connect('draw',self.draw_skin_swatch)
        box.pack_start(self.skin_swatch,False,False,0)
        self.all_colours=Gtk.CheckButton(label='All colours')
        self.all_colours.connect('toggled',self.switch_skin_palette)
        box.pack_start(self.all_colours,False,False,0)
        self.skin_channels=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=4,no_show_all=True)
        for name,attribute in (('Saturation','skin_saturation'),('Brightness','skin_brightness')):
            self.skin_channels.pack_start(self.label(name,'muted'),False,False,0)
            control=Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL,0,100,.1)
            control.set_draw_value(False)
            control.connect('value-changed',self.skin_changed)
            control.connect('scroll-event',self.scroll_sidebar)
            setattr(self,attribute,control)
            self.skin_channels.pack_start(control,False,False,0)
        box.pack_start(self.skin_channels,False,False,0)
        self.freckles_enabled=Gtk.CheckButton(label='Freckles')
        self.freckles_enabled.connect('toggled',self.toggle_freckles)
        box.pack_start(self.freckles_enabled,False,False,0)
        self.freckles=Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL,0,100,1)
        self.freckles.set_value(24)
        self.freckles.set_sensitive(False)
        self.freckles.set_draw_value(False)
        self.freckles.connect('value-changed',self.skin_changed)
        self.freckles.connect('scroll-event',self.scroll_sidebar)
        box.pack_start(self.freckles,False,False,0)
        box.pack_start(self.label('Paint skin features','section'),False,False,0)
        tools=Gtk.Grid(column_spacing=5,row_spacing=5,column_homogeneous=True)
        self.paint_buttons={}
        group=None
        for index,(key,title) in enumerate(((None,'⊘  Off'),*FEATURES.items())):
            button=Gtk.RadioButton.new_with_label_from_widget(group,title)
            if group is None:
                group=button
            button.set_mode(False)
            button.get_style_context().add_class('motion-tile')
            button.connect('toggled',self.select_paint,key)
            self.paint_buttons[key]=button
            tools.attach(button,index%2,index//2,1,1)
        box.pack_start(tools,False,False,0)
        self.brush_readout=self.label('10 cm','value')
        box.pack_start(self.brush_readout,False,False,0)
        box.pack_start(self.label('Ctrl + scroll changes brush diameter','muted'),False,False,0)
        reset=Gtk.Button(label='Reset skin features')
        reset.connect('clicked',self.reset_features)
        box.pack_start(reset,False,False,0)
        self.generate_skin_button=Gtk.Button(label='Generate skin')
        self.generate_skin_button.get_style_context().add_class('suggested-action')
        self.generate_skin_button.connect('clicked',self.start_skin)
        box.pack_start(self.generate_skin_button,False,False,0)
        return box

    def chosen_colour(self):
        if self.all_colours.get_active():
            return hsv_to_rgb(self.tone.get_value()/360,self.skin_saturation.get_value()/100,
                              self.skin_brightness.get_value()/100)
        return natural_colour(self.tone.get_value())

    def draw_skin_swatch(self,widget,context):
        context.set_source_rgb(*self.chosen_colour())
        context.rectangle(0,0,widget.get_allocated_width(),widget.get_allocated_height())
        context.fill()
        return False

    def switch_skin_palette(self,button):
        if self.skin_lock:
            return
        self.skin_lock=True
        if button.get_active():
            hue,saturation,value=rgb_to_hsv(*natural_colour(self.tone.get_value()))
            self.tone.set_range(0,360)
            self.tone.set_value(hue*360)
            self.skin_saturation.set_value(saturation*100)
            self.skin_brightness.set_value(value*100)
            self.skin_channels.set_no_show_all(False)
            self.skin_channels.show_all()
        else:
            self.tone.set_range(0,100)
            self.tone.set_value(DEFAULT_TONE)
            self.skin_channels.hide()
            self.skin_channels.set_no_show_all(True)
        self.skin_lock=False
        self.skin_changed()

    def toggle_freckles(self,button):
        self.skin_lock=True
        self.freckles.set_sensitive(button.get_active())
        if button.get_active():
            self.freckles.set_value(24)
        self.skin_lock=False
        self.skin_changed()

    def reset_skin_for_model(self):
        self.skin_lock=True
        self.all_colours.set_active(False)
        self.tone.set_range(0,100)
        self.tone.set_value(DEFAULT_TONE)
        self.skin_channels.hide()
        self.skin_channels.set_no_show_all(True)
        self.freckles_enabled.set_active(False)
        self.freckles.set_sensitive(False)
        self.freckles.set_value(24)
        self.paint_buttons[None].set_active(True)
        self.skin_stamps=[]
        self.skin_lock=False
        self.skin_changed()

    def reset_features(self,_button):
        self.skin_lock=True
        self.skin_stamps=[]
        self.freckles_enabled.set_active(False)
        self.freckles.set_sensitive(False)
        self.freckles.set_value(24)
        self.skin_lock=False
        self.skin_changed()

    def skin_changed(self,*_args):
        if self.skin_lock or self.model is None:
            return
        self.cancel_skin()
        self.skin_generated=False
        self.skin_detail=None
        self.invalidate_preview()
        self.skin_swatch.queue_draw()
        mask=np.zeros(len(self.model[0]),dtype='f4')
        self.model.skin=complexion(self.model,self.model_config,self.chosen_colour(),
                                    self.freckles.get_value()/100 if self.freckles_enabled.get_active() else 0,
                                    self.skin_stamps,feature_mask=mask)
        self.skin_rest=np.ascontiguousarray(np.column_stack((self.model[0],mask)),dtype='f4')
        self.update_surface_material()
        self.stack.set_visible_child_name('gl')
        self.gl.queue_render()
        self.export.set_sensitive(self.can_export())

    def select_paint(self,button,key):
        if not button.get_active():
            return
        if self.paint_tool is None or key is None:
            self.brush_size=10
            if hasattr(self,'brush_readout'):
                self.brush_readout.set_text('10 cm')
        self.paint_tool=key
        if key is None:
            self.leave_brush()
            if hasattr(self,'model') and self.model is not None:
                self.queue_preview()

    def paint_enabled(self):
        return self.stage_key=='skin' and self.paint_tool is not None and self.model is not None and self.skin_job is None

    def locate_brush(self,widget,x,y):
        vertices=self.motion_vertices if self.motion_vertices is not None else self.model[0]
        width,height=max(1,widget.get_allocated_width()),max(1,widget.get_allocated_height())
        return brush_hit(self.view.orbit,width,height,x,y,vertices,self.model[1])

    def refresh_brush(self):
        self.brush_idle=None
        if not self.paint_enabled() or self.brush_pointer is None:
            return False
        widget,x,y=self.brush_pointer
        point,normal,index,_=self.locate_brush(widget,x,y)
        self.view.brush=brush_ring(point,normal,self.brush_size/100,index is not None)
        window=widget.get_window()
        if window is not None:
            window.set_cursor(Gdk.Cursor.new_for_display(window.get_display(),Gdk.CursorType.BLANK_CURSOR))
        if self.stack.get_visible_child_name()!='gl':
            self.invalidate_preview()
            self.stack.set_visible_child_name('gl')
        self.gl.queue_render()
        return False

    def leave_brush(self,widget=None,_event=None):
        if not hasattr(self,'view'):
            return False
        self.brush_pointer=None
        if self.brush_idle is not None:
            GLib.source_remove(self.brush_idle)
            self.brush_idle=None
        if self.view.brush is not None:
            self.view.brush=None
            self.gl.queue_render()
        if hasattr(self,'viewport_input'):
            for area in (self.viewport_input,self.gl):
                window=area.get_window()
                if window is not None:
                    window.set_cursor(None)
        if widget is not None and widget.get_window() is not None:
            widget.get_window().set_cursor(None)
        return False

    def paint_at(self,widget,event):
        point,normal,index,bary=self.locate_brush(widget,event.x,event.y)
        if index is None:
            return False
        triangle=self.model[0][self.model[1][index]]
        centre=bary@triangle
        rest_normal=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0])
        rest_normal/=max(np.linalg.norm(rest_normal),1e-10)
        self.skin_stamps.append(Stamp(self.paint_tool,tuple(centre),tuple(rest_normal),self.brush_size/100))
        self.skin_changed()
        return True

    def cancel_skin(self):
        if self.skin_job is not None:
            self.skin_job.set()
            self.skin_job=None
            self.generate_skin_button.set_sensitive(True)

    def start_skin(self,_button=None):
        if self.model is None or self.skin_job is not None:
            return
        self.invalidate_preview()
        self.leave_brush()
        self.paint_buttons[None].set_active(True)
        job=threading.Event()
        self.skin_job=job
        self.generate_skin_button.set_sensitive(False)
        self.export.set_sensitive(False)
        self.set_status(1,'Preparing skin bake')
        model=self.model
        config=self.model_config
        colour=self.chosen_colour()
        freckles=self.freckles.get_value()/100 if self.freckles_enabled.get_active() else 0
        stamps=tuple(self.skin_stamps)
        growth=self.hair_growth
        mask=scalp_region(growth.vertices,growth.head,growth.scale,growth.sex) if growth is not None else None
        def report(percent,label):
            GLib.idle_add(self.skin_progress,job,percent,label)
        def go():
            try:
                material=bake_skin(model,config,colour,freckles,stamps,mask,report,job.is_set)
                GLib.idle_add(self.skin_baked,job,model,material,None)
            except InterruptedError:
                pass
            except Exception as error:
                GLib.idle_add(self.skin_baked,job,model,None,str(error))
        threading.Thread(target=go,daemon=True).start()

    def skin_progress(self,job,percent,label):
        if self.skin_job is job and not job.is_set():
            self.set_status(percent,label)
        return False

    def skin_baked(self,job,model,material,error):
        if self.skin_job is not job or self.model is not model or job.is_set():
            return False
        self.skin_job=None
        self.generate_skin_button.set_sensitive(True)
        if error:
            self.set_status(0,f'Skin bake failed · {error}')
        else:
            self.model.skin,self.skin_detail,mask=material
            self.skin_rest=np.ascontiguousarray(np.column_stack((self.model[0],mask)),dtype='f4')
            self.skin_generated=True
            self.update_surface_material()
            self.set_status(100,'Skin material ready')
            self.gl.queue_render()
            self.queue_preview()
        self.export.set_sensitive(self.can_export())
        return False

    def create_sidebar(self, overlay):
        shell=Gtk.EventBox(visible_window=True)
        shell.set_halign(Gtk.Align.START)
        shell.set_valign(Gtk.Align.START)
        self.sidebar=shell
        outer=Gtk.Box()
        shell.add(outer)
        self.stage_arrows=[]
        for index,kind in enumerate(('previous','next')):
            button=self.icon_button(kind,'Previous stage' if index==0 else 'Next stage',
                                    lambda _button,delta=(-1,1)[index]:self.cycle_stage(delta))
            button.set_valign(Gtk.Align.CENTER)
            style=button.get_style_context()
            style.add_class('sidebar-direction')
            style.add_class('sidebar-'+kind)
            self.stage_arrows.append(button)
        outer.pack_start(self.stage_arrows[0],False,False,0)
        frame=Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        frame.get_style_context().add_class('sidebar')
        outer.pack_start(frame,False,False,0)
        outer.pack_start(self.stage_arrows[1],False,False,0)
        self.sidebar_frame=frame
        self.sidebar_top=top=Gtk.EventBox(visible_window=True,above_child=True,height_request=8)
        top.get_style_context().add_class('sidebar-grip')
        frame.pack_start(top,False,False,0)
        self.sidebar_header=header=Gtk.EventBox(visible_window=True,above_child=True)
        title=Gtk.Box(spacing=4)
        self.sidebar_title=self.label('','sidebar-title')
        title.pack_start(self.sidebar_title,True,True,0)
        self.sidebar_move=icon=Gtk.DrawingArea(width_request=36,height_request=30)
        icon.connect('draw',self.draw_control_icon,'move')
        title.pack_end(icon,False,False,0)
        header.set_tooltip_text('Drag to move. Right-click the move icon to reset the sidebar.')
        header.add(title)
        frame.pack_start(header,False,False,0)
        frame.pack_start(self.sidebar_scroll,True,True,0)
        self.sidebar_bottom=bottom=Gtk.EventBox(visible_window=True,above_child=True,height_request=8)
        bottom.get_style_context().add_class('sidebar-grip')
        frame.pack_end(bottom,False,False,0)
        for widget,action in ((top,'top'),(bottom,'bottom'),(header,'move')):
            widget.add_events(Gdk.EventMask.BUTTON_PRESS_MASK|Gdk.EventMask.BUTTON_RELEASE_MASK|
                              Gdk.EventMask.POINTER_MOTION_MASK|Gdk.EventMask.ENTER_NOTIFY_MASK)
            widget.connect('enter-notify-event',self.sidebar_cursor,action)
            widget.connect('button-press-event',self.begin_sidebar_drag,action)
            widget.connect('motion-notify-event',self.drag_sidebar)
            widget.connect('button-release-event',self.end_sidebar_drag)
        overlay.add_overlay(shell)

    def sidebar_cursor(self,widget,_event,action):
        cursor=Gdk.Cursor.new_from_name(widget.get_display(),'move' if action=='move' else 'ns-resize')
        window=widget.get_event_window() if hasattr(widget,'get_event_window') else widget.get_window()
        if window:
            window.set_cursor(cursor)
        if _event.window and _event.window != window:
            _event.window.set_cursor(cursor)
        return False

    def sidebar_viewport_resized(self,_overlay,_allocation):
        if not self.sidebar_layout_pending:
            self.sidebar_layout_pending=True
            GLib.idle_add(self.layout_sidebar)

    def layout_sidebar(self):
        self.sidebar_layout_pending=False
        self.place_sidebar(self.editor_overlay)
        return False

    def place_sidebar(self,overlay):
        width,available=overlay.get_allocated_width(),overlay.get_allocated_height()
        if width<100 or available<100:
            return None
        default_height=round(.9*available)
        x,y,height=self.sidebar_geometry or (10,(available-default_height)//2,default_height)
        height=max(100,min(height,available))
        x=max(0,min(x,width-386))
        y=max(0,min(y,available-height))
        if self.sidebar.get_margin_start()!=x:
            self.sidebar.set_margin_start(x)
        if self.sidebar.get_margin_top()!=y:
            self.sidebar.set_margin_top(y)
        if self.sidebar_frame.get_size_request()!=(322,height):
            self.sidebar_frame.set_size_request(322,height)
        return x,y,height

    def save_sidebar(self):
        try:
            geometry=list(self.sidebar_geometry) if self.sidebar_geometry is not None else None
            self.write_preferences(sidebar_geometry=geometry)
        except (OSError,GLib.Error):
            self.status.set_text('Sidebar settings could not be saved.')

    def begin_sidebar_drag(self,widget,event,action):
        if event.button==3 and action=='move':
            icon=self.sidebar_move.translate_coordinates(widget,0,0)
            if icon and event.x>=icon[0] and event.y>=icon[1]:
                self.sidebar_geometry=None
                self.place_sidebar(self.editor_overlay)
                self.save_sidebar()
                return True
        if event.button!=1:
            return False
        geometry=self.place_sidebar(self.editor_overlay)
        if geometry is None:
            return False
        self.sidebar_drag=(action,event.x_root,event.y_root,geometry)
        if widget is not None:
            widget.grab_add()
        return True

    def drag_sidebar(self,_widget,event):
        if self.sidebar_drag is None:
            return False
        action,rx,ry,(x,y,height)=self.sidebar_drag
        dx,dy=round(event.x_root-rx),round(event.y_root-ry)
        if action=='move':
            x+=dx
            y=max(0,y+dy)
        elif action=='top':
            dy=max(-y,min(dy,height-100))
            y+=dy
            height-=dy
        else:
            height=max(100,min(height+dy,self.editor_overlay.get_allocated_height()-y))
        self.sidebar_geometry=(x,y,height)
        self.place_sidebar(self.editor_overlay)
        return True

    def end_sidebar_drag(self,widget,event):
        if event.button!=1 or self.sidebar_drag is None:
            return False
        if widget is not None:
            widget.grab_remove()
        self.sidebar_drag=None
        self.sidebar_geometry=self.place_sidebar(self.editor_overlay) or self.sidebar_geometry
        self.save_sidebar()
        return True

    def set_motion_stages(self,enabled):
        self.stage_available=set(self.stage_titles) if enabled else {'anatomy'}
        if self.stage_key not in self.stage_available:
            self.show_stage_panel('anatomy')
        for arrow in self.stage_arrows:
            arrow.set_sensitive(enabled and not self.hair_menu and not self.hair_colour_menu and self.hair_job is None and self.distribution_kind is None)

    def show_stage_panel(self,key):
        if key not in self.stage_available:
            return
        if self.hair_menu:
            self.close_hairstyles(False)
        if self.hair_colour_menu:
            self.close_hair_colour(False)
        if self.distribution_kind is not None:
            self.close_distribution(False)
        changed=self.sidebar_stack.get_visible_child_name()!=key
        self.stage_key=key
        if key!='skin':
            self.paint_buttons[None].set_active(True)
            self.leave_brush()
        self.sidebar_title.set_text(self.stage_titles[key])
        self.sidebar_stack.set_visible_child_name(key)
        if changed:
            adjustment=self.sidebar_scroll.get_vadjustment()
            adjustment.set_value(adjustment.get_lower())
        for arrow in self.stage_arrows:
            arrow.set_sensitive(len(self.stage_available)>1 and self.hair_job is None)
        if key!='anatomy':
            self.queue_preview()

    def cycle_stage(self,delta):
        if not self.hair_menu and not self.hair_colour_menu and self.hair_job is None and self.distribution_kind is None:
            order=[key for key in self.stage_titles if key in self.stage_available]
            self.show_stage_panel(order[(order.index(self.stage_key)+delta)%len(order)])

    @staticmethod
    def editor_actions(apply,close,apply_label='Apply'):
        row=Gtk.Box(spacing=6,homogeneous=True)
        for title,style,action in ((apply_label,'suggested-action',apply),('Close','close-styles',close)):
            button=Gtk.Button(label=title)
            button.get_style_context().add_class(style)
            button.connect('clicked',lambda _,callback=action:callback())
            row.pack_start(button,True,True,0)
        return row

    @staticmethod
    def max_cup(config):
        return max((cup for cup in range(26) if feasible(replace(config,cup=cup))),default=0)

    def open_distribution(self,kind):
        if not self.sex_selected or self.busy or self.distribution_kind:
            return
        self.distribution_return_scroll=self.sidebar_scroll.get_vadjustment().get_value()
        self.distribution_kind=kind
        self.distribution_config=self.config
        panel,preview=self.distribution_panels[kind]
        panel.show_all()
        self.sidebar_title.set_text('Bone Size' if kind=='bone' else f'{kind.title()} Distribution')
        self.sidebar_stack.set_visible_child_name(f'{kind}-distribution')
        self.sidebar_scroll.get_vadjustment().set_value(0)
        for arrow in self.stage_arrows:
            arrow.set_sensitive(False)
        self.refresh()
        preview.queue_draw()

    def change_distribution(self,name,value):
        if self.distribution_config is not None:
            proposed=replace(self.distribution_config,**{name:value})
            if name=='bone_distribution' and not feasible(proposed):
                return
            self.distribution_config=proposed
            self.refresh()

    def close_distribution(self,apply):
        if self.distribution_kind is None:
            return
        selected=self.distribution_config
        self.distribution_config=None
        self.distribution_kind=None
        if apply:
            self.config=selected
        self.show_stage_panel('anatomy')
        adjustment=self.sidebar_scroll.get_vadjustment()
        scroll=self.distribution_return_scroll
        GLib.idle_add(lambda:(adjustment.set_value(scroll),False)[1])
        self.refresh()

    def change_unit(self,button,unit):
        if button.get_active():
            self.height_unit=unit
            self.update_height_readout()

    def update_height_readout(self):
        if self.height_unit=='cm':
            self.height_readout.set_text(f'{self.config.height}cm')
        else:
            feet,inches=divmod(round(self.config.height/2.54),12)
            self.height_readout.set_text(f'{feet}ft {inches}in')

    def scroll_sidebar(self,_widget,event):
        if event.direction==Gdk.ScrollDirection.SMOOTH:
            _,_,step=event.get_scroll_deltas()
        else:
            step={Gdk.ScrollDirection.UP:-1.,Gdk.ScrollDirection.DOWN:1.}.get(event.direction,0.)
        adjustment=self.sidebar_scroll.get_vadjustment()
        adjustment.set_value(adjustment.get_value()+48*step)
        return True

    def add_scale(self,name,parent=None):
        scale=Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL,*LIMITS[name],1)
        scale.set_draw_value(False)
        scale.connect('scroll-event',self.scroll_sidebar)
        scale.set_digits(0)
        scale.connect('value-changed',lambda w:self.update_value(name,round(w.get_value())))
        (parent or self.options).pack_start(scale,False,False,0)
        self.scales[name]=scale
        return scale

    def update_value(self,name,value):
        if self.lock:
            return
        target=self.distribution_config if self.distribution_config is not None else self.config
        values=self.valid_values(name,target)
        if values:
            target=replace(target,**{name:min(values,key=lambda v:abs(v-value))})
        if self.distribution_config is not None:
            self.distribution_config=target
        else:
            self.config=target
        self.refresh()

    def valid_values(self,name,config=None):
        low,high=LIMITS[name]
        if config is None:
            config=self.config
        return [i for i in range(low,high+1) if feasible(replace(config,**{name:i}))]

    def change_sex(self,widget,sex):
        if not self.lock and widget.get_active() and (not self.sex_selected or sex!=self.config.sex):
            self.sex_selected=True
            candidate=replace(self.config,sex=sex,height=162 if sex=='female' else 177)
            if not feasible(candidate):
                candidate=replace(candidate,bmi=25,muscle=100,cup=2,glutes=100)
            self.config=candidate
            for container in (self.options,self.actions):
                for child in container.get_children():
                    child.show_all()
                container.show()
            self.refresh()
            self.set_busy(False)

    def step_profile(self,direction):
        current=self.distribution_config or self.config
        profile=(current.profile+direction)%len(PROFILES)
        if self.distribution_config is not None:
            self.change_distribution('profile',profile)
        else:
            self.config=replace(current,profile=profile)
            self.refresh()

    def default_config(self):
        return Config(sex=self.config.sex,height=162 if self.config.sex=='female' else 177)

    def reset_defaults(self,_button):
        self.config=self.default_config()
        self.refresh()

    def hair_channel(self,name,value):
        self.hair_channels.pack_start(self.label(name,'muted'),False,False,0)
        slider=Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL,0,100,1)
        slider.set_draw_value(False)
        slider.set_value(value)
        slider.connect('value-changed',self.update_hair_colour)
        slider.connect('scroll-event',self.scroll_sidebar)
        self.hair_channels.pack_start(slider,False,False,0)
        return slider

    def selected_hair_colour_state(self):
        return (self.hair_custom.get_active(),self.hair_tone.get_value(),
                self.hair_saturation.get_value(),self.hair_value.get_value())

    @staticmethod
    def colour_from_state(state):
        custom,tone,saturation,value=state
        return hair_colour(tone,custom,saturation/100,value/100)

    def restore_hair_colour_controls(self,state):
        self.hair_colour_lock=True
        custom,tone,saturation,value=state
        self.hair_custom.set_active(custom)
        self.hair_tone.set_range(0,360 if custom else 7)
        self.hair_tone.set_value(tone)
        self.hair_saturation.set_value(saturation)
        self.hair_value.set_value(value)
        self.hair_channels.set_no_show_all(not custom)
        if custom:
            self.hair_channels.show_all()
        else:
            self.hair_channels.hide()
        self.hair_colour_lock=False
        self.hair_swatch.queue_draw()

    def draw_hair_swatch(self,widget,context):
        context.set_source_rgb(*self.colour_from_state(self.selected_hair_colour_state()))
        context.paint()
        return False

    def change_hair_palette(self,button):
        if self.hair_colour_lock:
            return
        self.hair_colour_lock=True
        custom=button.get_active()
        if custom:
            hue,saturation,value=rgb_to_hsv(*hair_colour(self.hair_tone.get_value()))
            state=(True,hue*360,saturation*100,value*100)
        else:
            old=self.colour_from_state((True,self.hair_tone.get_value(),
                                       self.hair_saturation.get_value(),self.hair_value.get_value()))
            tone=min(np.linspace(0,7,701),key=lambda x:np.linalg.norm(np.asarray(hair_colour(x))-old))
            state=(False,tone,75,65)
        self.restore_hair_colour_controls(state)
        self.update_hair_colour(button)

    def tinted_hair(self,layers):
        return [(geometry,self.hair_colour if index==0 else rgb,alpha)
                for index,(geometry,rgb,alpha) in enumerate(layers)]

    def update_hair_colour(self,_slider):
        if self.hair_colour_lock:
            return
        self.hair_swatch.queue_draw()
        if self.hair_colour_menu and not np.allclose(
                self.colour_from_state(self.selected_hair_colour_state()),self.hair_colour):
            self.preview_hair(self.hair_applied,self.hair_applied_value,
                              self.colour_from_state(self.selected_hair_colour_state()))
        elif self.hair_colour_menu and self.hair_preview_active:
            self.preview_hair(self.hair_applied,self.hair_applied_value,self.hair_colour)

    def open_hair_colour(self,_button=None):
        if self.hair_applied is None or self.hair_job is not None or self.hair_menu:
            return
        self.hair_colour_menu=True
        self.export.set_sensitive(False)
        self.restore_hair_colour_controls(self.hair_colour_state)
        self.sidebar_title.set_text('Hair Colour')
        self.sidebar_stack.set_visible_child_name('hair-colour')
        self.sidebar_scroll.get_vadjustment().set_value(0)
        for arrow in self.stage_arrows:
            arrow.set_sensitive(False)

    def close_hair_colour(self,generate):
        if not self.hair_colour_menu:
            return
        state=self.selected_hair_colour_state()
        self.hair_colour_menu=False
        if generate:
            self.submit_hair(self.hair_applied,self.hair_applied_value,state)
        else:
            self.restore_hair_colour_controls(self.hair_colour_state)
            self.restore_hair_preview()
        self.show_stage_panel(self.stage_key)
        self.export.set_sensitive(self.can_export())

    def preview_hair(self,key,value,colour):
        if self.model is None or self.motion is None:
            return
        if not self.hair_preview_active:
            self.stop_motion()
            self.hair_preview_active=True
            self.preview_hair_key=None
            self.preview_hair_packed=vertex_data(self.motion_vertices if self.motion_vertices is not None else self.model[0],self.model[1])
        self.invalidate_preview()
        packed=self.preview_hair_packed
        if self.preview_hair_key!=(key,value):
            self.preview_hair_key=(key,value)
            self.preview_hair_geometry=None
            entry=self.hair_style_options.get(key)
            if entry is not None:
                region=min(float(self.hair_growth.head[2])-.68,float(packed[:,2].max())-.40)
                contact=SkinContact(packed,region)
                groom=Groom(self.hair_growth,entry,value)
                self.preview_hair_geometry=groom.quick_preview(packed,contact)
        layers=[] if self.preview_hair_geometry is None else [(self.preview_hair_geometry,colour,.53)]
        self.view.set_finish(None)
        self.view.set_scalp(None,colour)
        self.view.update_motion(packed,self.model[1],layers)
        self.stack.set_visible_child_name('gl')
        self.gl.queue_render()
        self.export.set_sensitive(False)

    def restore_hair_preview(self):
        if self.hair_preview_active:
            self.hair_preview_active=False
            self.preview_hair_geometry=None
            self.preview_hair_packed=None
            self.change_hair()

    def build_hair_panel(self, sex):
        directory=Path(GLib.get_user_data_dir())/'wallaby-char'/'hairstyles'
        previous=directory.parent.parent/'wallaby-character-builder'/'hairstyles'
        if previous.is_dir():
            directory.mkdir(parents=True,exist_ok=True)
            for old_file in previous.glob('*.hair'):
                target=directory/old_file.name
                if not target.exists():
                    shutil.copyfile(old_file,target)
        self.hair_style_options={}
        for entry in styles(sex,directory):
            key=entry.recipe if entry.id==BUILTIN_STYLES[entry.recipe].id else entry.id
            self.hair_style_options[key]=entry
        self.hair_selected=None

    def open_hairstyles(self,_button=None):
        if self.hair_growth is None or self.hair_menu or self.hair_job is not None:
            return
        self.hair_menu=True
        self.export.set_sensitive(False)
        self.hair_selected=self.hair_applied
        self.hair_draft_value=self.hair_applied_value
        self.sidebar_title.set_text('Hairstyles')
        self.hair_filter.set_text('')
        self.populate_hairstyles()
        self.sidebar_stack.set_visible_child_name('hairstyles')
        self.sidebar_scroll.get_vadjustment().set_value(0)
        for arrow in self.stage_arrows:
            arrow.set_sensitive(False)

    def close_hairstyles(self,generate):
        if not self.hair_menu:
            return
        if self.hair_adjustment is not None:
            self.finish_hair_adjustment(generate)
        self.hair_menu=False
        if generate:
            self.submit_hair(self.hair_selected,self.hair_draft_value,self.hair_colour_state)
        else:
            self.hair_selected=self.hair_applied
            self.hair_draft_value=self.hair_applied_value
            self.restore_hair_preview()
        self.show_stage_panel(self.stage_key)
        self.export.set_sensitive(self.can_export())

    def populate_hairstyles(self):
        if not self.hair_menu:
            return
        query=self.hair_filter.get_text().casefold().split()
        choices=[(None,None),*self.hair_style_options.items()]
        if not query:
            choices.sort(key=lambda entry:entry[0]!=self.hair_selected)
        for child in self.hair_grid.get_children():
            self.hair_grid.remove(child)
        group=Gtk.RadioButton()
        self.hair_buttons={}
        for key,entry in choices:
            name=entry.name if entry else 'Not set'
            searchable=f'{name} {" ".join(entry.tags) if entry else ""}'.casefold()
            if not all(term in searchable for term in query):
                continue
            index=len(self.hair_buttons)
            button=Gtk.RadioButton.new_from_widget(group)
            button.set_mode(False)
            button.get_style_context().add_class('motion-tile')
            if entry:
                button.set_tooltip_text(entry.tooltip+'\nAdjustable: '+entry.property_label+
                                        '\nHold right mouse button to adjust.')
            else:
                button.set_tooltip_text('Not set · Remove the hairstyle.')
            button.add_events(Gdk.EventMask.BUTTON_PRESS_MASK|Gdk.EventMask.BUTTON_RELEASE_MASK|
                              Gdk.EventMask.POINTER_MOTION_MASK)
            button.connect('button-press-event',self.hair_tile_press,key)
            button.connect('motion-notify-event',self.hair_adjust_move)
            button.connect('button-release-event',self.hair_adjust_release)
            tile=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=3)
            icon=Gtk.DrawingArea(width_request=62,height_request=59)
            icon.connect('draw',self.draw_hair_tile,entry)
            tile.pack_start(icon,False,False,0)
            label=Gtk.Label(label=name)
            label.set_line_wrap(True)
            label.set_max_width_chars(14)
            tile.pack_start(label,False,False,0)
            button.add(tile)
            button.set_active(key==self.hair_selected)
            button.connect('toggled',self.choose_hair,key)
            button.connect('clicked',self.choose_hair,key)
            self.hair_grid.attach(button,index%2,index//2,1,1)
            self.hair_buttons[key]=button
        self.hair_grid.show_all()

    def draw_hair_tile(self,widget,context,entry):
        if entry is None:
            return self.draw_eye_icon(widget,context,None)
        adjusting=self.hair_adjustment is not None and self.hair_adjustment['entry'].id==entry.id
        return draw_style_icon(widget,context,entry,adjusting)

    def hair_tile_press(self,widget,event,key):
        if event.button!=3 or key!=self.hair_selected or key is None:
            return False
        return self.begin_hair_adjustment(widget,event)

    def begin_hair_adjustment(self,widget,event):
        if not self.hair_menu or widget is not self.hair_buttons.get(self.hair_selected):
            return False
        entry=self.hair_style_options.get(self.hair_selected)
        if (self.hair_adjustment is not None or self.hair_job is not None or entry is None
                or self.model is None or self.model_config!=self.config):
            return False
        value=self.hair_draft_value
        tooltip=DragSlider(widget,event,entry.property_label,100,value)
        self.hair_adjustment={'widget':widget,'entry':entry,'tooltip':tooltip,'x':event.x_root,
                              'start':value,'value':value}
        widget.grab_add()
        self.hair_grid.queue_draw()
        self.draw_hair_adjustment()
        return True

    def hair_adjust_move(self,_widget,event):
        drag=self.hair_adjustment
        if drag is None:
            return False
        value=int(np.clip(round(drag['start']+(event.x_root-drag['x'])/2),0,100))
        if value!=drag['value']:
            drag['value']=value
            drag['tooltip'].set_value(value)
            if self.hair_adjust_idle is None:
                self.hair_adjust_idle=GLib.idle_add(self.draw_hair_adjustment)
        return True

    def draw_hair_adjustment(self):
        self.hair_adjust_idle=None
        drag=self.hair_adjustment
        if drag is not None:
            self.preview_hair(self.hair_selected,drag['value'],self.hair_colour)
        return False

    def hair_adjust_release(self,_widget,event):
        if event.button==3 and self.hair_adjustment is not None:
            self.finish_hair_adjustment(True)
            return True
        return False

    def finish_hair_adjustment(self,apply):
        drag=self.hair_adjustment
        if drag is None:
            return
        self.hair_adjustment=None
        drag['widget'].grab_remove()
        drag['tooltip'].close()
        self.hair_grid.queue_draw()
        if apply:
            self.hair_draft_value=drag['value']
        if self.hair_menu:
            self.preview_hair(self.hair_selected,self.hair_draft_value,self.hair_colour)

    def cancel_hair(self):
        if self.hair_job is not None:
            self.hair_job.set()
            self.hair_job=None
        self.hair_picker.set_sensitive(True)
        self.hair_colour_picker.set_sensitive(self.hair_applied is not None)

    def choose_hair(self,button,key):
        if not button.get_active() or self.hair_growth is None or not self.hair_menu:
            return
        if self.hair_selected==key and self.hair_preview_active:
            return
        if self.hair_selected!=key or self.hair_draft_value is None:
            entry=self.hair_style_options.get(key)
            self.hair_draft_value=(self.hair_applied_value if key==self.hair_applied else
                                   self.hair_values.get(entry.id,entry.default)) if entry else None
        self.hair_selected=key
        self.preview_hair(key,self.hair_draft_value,self.hair_colour)
        if not self.hair_filter.get_text().strip():
            GLib.idle_add(self.populate_hairstyles)

    def submit_hair(self,key,value,state):
        self.cancel_hair()
        colour=self.colour_from_state(state)
        if key is None:
            self.hair_applied=self.hair_selected=None
            self.hair_applied_value=None
            self.groom=self.styled_scalp=None
            self.hair_colour_picker.set_sensitive(False)
            self.hair_preview_active=False
            self.preview_hair_geometry=None
            self.preview_hair_packed=None
            self.set_status(100,'Hairstyle removed')
            self.change_hair()
            return
        entry=self.hair_style_options[key]
        self.preview_hair(key,value,colour)
        growth=self.hair_growth
        model=self.model
        job=threading.Event()
        self.hair_job=job
        self.hair_picker.set_sensitive(False)
        self.hair_colour_picker.set_sensitive(False)
        self.export.set_sensitive(False)
        self.hair_stage(job,8,'Fitting hairstyle to scalp…')
        for arrow in self.stage_arrows:
            arrow.set_sensitive(False)

        def report(percent,label):
            GLib.idle_add(self.hair_stage,job,percent,label)

        def make_style():
            if job.is_set():
                return
            try:
                groom=Groom(growth,entry,value)
                if entry.recipe=='bald':
                    report(45,'Baking scalp and follicle colour…')
                    scalp=ScalpBake.make(growth,entry,value=value,colour=colour)
                else:
                    report(28,'Settling guide strands…')
                    groom.settle(vertex_data(model[0],model[1]))
                    if job.is_set():
                        return
                    report(62,'Baking fibre pigmentation…')
                    groom.finish=HairFinish.bake(groom,growth,colour=colour,progress=report)
                    scalp=groom.finish.scalp
                if not job.is_set():
                    report(96,'Preparing final material…')
                    GLib.idle_add(self.hair_ready,job,key,value,state,groom,scalp,None)
            except Exception as error:
                GLib.idle_add(self.hair_ready,job,key,value,state,None,None,str(error))
        self.hair_executor.submit(make_style)

    def hair_stage(self,job,percent,label):
        if self.hair_job is job:
            self.set_status(percent,label)
        return False

    def hair_ready(self,job,key,value,state,groom,scalp,error):
        if self.hair_job is not job:
            return False
        self.cancel_hair()
        self.hair_preview_active=False
        self.preview_hair_geometry=None
        self.preview_hair_packed=None
        if error:
            self.hair_selected=self.hair_applied
            self.restore_hair_colour_controls(self.hair_colour_state)
            self.set_status(0,f'Hairstyle failed · {error}')
        else:
            self.groom=groom
            self.styled_scalp=scalp
            self.hair_applied=self.hair_selected=key
            self.hair_applied_value=self.hair_draft_value=value
            self.hair_colour_state=state
            self.hair_colour=self.colour_from_state(state)
            self.hair_values[groom.definition.id]=value
            status=f'{groom.definition.name} ready'
            try:
                self.write_preferences(hair_properties=self.hair_values)
            except (OSError,GLib.Error):
                status+=' · Could not save the hairstyle adjustment.'
            self.set_status(100,status)
        self.hair_colour_picker.set_sensitive(self.hair_applied is not None)
        self.set_motion_stages(self.model_config==self.config)
        self.change_hair()
        self.export.set_sensitive(self.can_export())
        return False

    def change_hair(self,_button=None):
        if self.motion is None or self.motion_vertices is None:
            return
        self.invalidate_preview()
        self.draw_character(self.motion_vertices)
        if self.motion_key in GAIT_KEYS:
            self.choose_motion(self.motion_buttons[self.motion_key],self.motion_key)
        else:
            self.queue_preview()

    def draw_character(self,vertices):
        self.update_surface_material()
        self.view.set_scalp(self.styled_scalp,self.hair_colour)
        faces=self.model[1]
        self.hair_layers=[]
        if self.groom is not None and self.groom.style!='bald':
            packed=vertex_data(vertices,faces)
            self.hair_layers=self.tinted_hair(self.groom.advance(packed))
            self.view.set_finish(self.groom.finish)
            self.view.update_motion(packed,faces,self.hair_layers)
        else:
            self.view.update_layers([((vertices,faces),(.60,.68,.76),1.)])
        self.gl.queue_render()

    def build_motion_panel(self):
        group=None
        for title,choices in (('Poses',POSES),('Animation loops',GAITS)):
            self.motion_panel.pack_start(self.label(title,'section'),False,False,0)
            grid=Gtk.Grid(column_spacing=6,row_spacing=6,column_homogeneous=True)
            self.motion_panel.pack_start(grid,False,False,0)
            for index,(key,label) in enumerate(choices):
                button=Gtk.RadioButton.new_from_widget(group)
                group=button
                button.set_mode(False)
                button.get_style_context().add_class('motion-tile')
                tile=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=3)
                icon=Gtk.DrawingArea()
                icon.set_size_request(62,66)
                icon.connect('draw',self.draw_motion_icon,key)
                tile.pack_start(icon,False,False,0)
                tile.pack_start(Gtk.Label(label=label),False,False,0)
                button.add(tile)
                button.connect('toggled',self.choose_motion,key)
                grid.attach(button,index%2,index//2,1,1)
                self.motion_buttons[key]=button

    @staticmethod
    def draw_motion_icon(widget,cr,key):
        cr.translate(widget.get_allocated_width()/2-31,0)
        cr.set_source_rgb(.76,.88,.96)
        cr.set_line_width(2.4)
        cr.set_line_cap(1)
        cr.arc(31,11,5,0.,2*np.pi)
        cr.stroke()
        limbs={
            'tpose':((18,25,5,24),(44,25,57,24),(27,48,25,61),(35,48,37,61)),
            'stand':((24,38,23,49),(38,38,39,49),(27,48,26,61),(35,48,36,61)),
            'hips':((17,33,25,41),(45,33,37,41),(25,48,23,61),(38,49,40,61)),
            'male_walk':((23,30,16,37),(38,32,45,40),(23,48,16,60),(40,46,47,60)),
            'female_walk':((24,31,19,39),(39,31,45,38),(24,49,17,60),(40,48,46,60)),
            'male_run':((17,30,22,22),(44,32,50,28),(17,46,24,56),(47,43,52,52)),
            'female_run':((20,33,13,30),(42,27,50,21),(20,48,30,58),(45,42,51,50)),
        }[key]
        for (x,y),(mx,my,ex,ey) in zip(((25,24),(37,24),(28,40),(34,40)),limbs):
            cr.move_to(x,y)
            cr.line_to(mx,my)
            cr.line_to(ex,ey)
        cr.move_to(25,24)
        cr.line_to(37,24)
        cr.move_to(31,17)
        cr.line_to(31,40)
        cr.stroke()
        return False

    def choose_motion(self,button,key):
        if not button.get_active() or self.motion is None:
            return
        self.stop_motion()
        self.invalidate_preview()
        self.motion_key=key
        self.stack.set_visible_child_name('gl')
        if key not in GAIT_KEYS:
            self.show_motion(0.)
            self.set_status(100,LABELS[key])
            self.queue_preview()
            return
        rig=self.motion
        cancelled=threading.Event()
        self.motion_job=cancelled
        self.set_status(1,f'{LABELS[key]} · allocating animation')
        period=gait_period(key)
        # Cache one loop, including any hair, under the same 96 MiB cap.
        active_groom=self.groom if self.groom is not None and self.groom.style!='bald' else None
        growth=self.hair_growth
        def prepare():
            if cancelled.is_set():
                return
            try:
                groom=Groom(growth,active_groom.definition or active_groom.style,active_groom.value) if active_groom is not None else None
                if groom is not None:
                    groom.finish=active_groom.finish
                hair_count=0 if groom is None else groom.mesh_vertex_count
                stride_bytes=(len(rig.vertices)+hair_count)*6*np.dtype('f4').itemsize
                count=max(2,min(round(30*period),96*1024**2//stride_bytes))
                GLib.idle_add(self.motion_progress,cancelled,key,0,count,'Preparing frame cache')
                frames=np.empty((count,len(rig.vertices),6),dtype='f4')
                hair=[]
                metadata=[]
                # Warm the damped groom through one cycle before storing
                # its vertices so playback does not begin with a jump.
                cycles=2 if groom is not None else 1
                for cycle in range(cycles):
                    for i,frame in enumerate(frames):
                        if cancelled.is_set():
                            return
                        elapsed=(cycle*count+i)*period/count
                        if cycle==0:
                            vertices=rig.solve(key,phase_seconds=i*period/count)
                            frame[:]=vertex_data(vertices,rig.faces)
                        if groom is not None:
                            if cycle==0:
                                groom.settle(frame,elapsed)
                            else:
                                layers=groom.advance(frame,elapsed)
                                if i==0:
                                    metadata=[(faces,rgb,opacity) for (_,faces),rgb,opacity in layers]
                                    hair=[np.empty((count,len(points),6),dtype='f4')
                                          for (points,_),_,_ in layers]
                                for samples,((points,faces),_,_) in zip(hair,layers):
                                    samples[i]=vertex_data(points,faces)
                        step=cycle*count+i+1
                        stage=('Solving body and settling guides' if cycle==0 and groom is not None
                               else 'Caching hair motion' if cycle else 'Solving body motion')
                        GLib.idle_add(self.motion_progress,cancelled,key,step,cycles*count,stage)
                GLib.idle_add(self.start_loop,cancelled,frames,period,hair,metadata,None)
            except Exception as error:
                GLib.idle_add(self.start_loop,cancelled,None,period,[],[],str(error))
        self.motion_executor.submit(prepare)

    def motion_progress(self,job,key,done,total,stage):
        if self.motion_job is job and not job.is_set() and self.skin_job is None:
            self.set_status(min(98,3+round(95*done/total)),f'{LABELS[key]} · {stage} · {done}/{total}')
        return False

    def start_loop(self,job,frames,period,hair,metadata,error):
        if self.motion_job is not job or job.is_set():
            return False
        self.motion_job=None
        if error:
            self.set_status(0,f'Animation preparation failed. {error}')
            return False
        self.motion_clip=(frames,period)
        self.motion_hair=hair
        self.motion_hair_meta=metadata
        self.motion_hair_sample=[np.empty_like(layer[0]) for layer in hair]
        self.motion_sample=np.empty_like(frames[0])
        self.motion_clock=None
        self.motion_timer=self.gl.add_tick_callback(self.advance_motion)
        if self.skin_job is None:
            self.set_status(100,f'{LABELS[self.motion_key]} · looping in Simple View')
        return False

    def stop_motion(self):
        if self.motion_job is not None:
            self.motion_job.set()
            self.motion_job=None
        if self.motion_timer is not None:
            self.gl.remove_tick_callback(self.motion_timer)
            self.motion_timer=None
        self.motion_clip=None
        self.motion_hair=[]
        if self.groom is not None:
            self.groom.last_time=None

    def show_motion(self,elapsed):
        self.motion_vertices=self.motion.solve(self.motion_key,elapsed)
        self.draw_character(self.motion_vertices)
        self.stack.set_visible_child_name('gl')
        self.gl.queue_render()

    def advance_motion(self,_widget,clock):
        now=clock.get_frame_time()
        if self.motion_clock is None:
            self.motion_clock=now
        frames,period=self.motion_clip
        elapsed=(now-self.motion_clock)/1_000_000
        phase=(elapsed%period)/period*len(frames)
        index=int(phase)
        alpha=phase-index
        left=frames[index]
        right=frames[(index+1)%len(frames)]
        np.subtract(right,left,out=self.motion_sample)
        self.motion_sample*=alpha
        self.motion_sample+=left
        self.motion_vertices=self.motion_sample[:,:3]
        for samples,display in zip(self.motion_hair,self.motion_hair_sample):
            first=samples[index]
            last=samples[(index+1)%len(frames)]
            np.subtract(last,first,out=display)
            display*=alpha
            display+=first
        self.hair_layers=self.tinted_hair(
            [((data[:,:3],faces),rgb,opacity)
             for data,(faces,rgb,opacity) in zip(self.motion_hair_sample,self.motion_hair_meta)])
        self.view.set_finish(self.groom.finish if self.hair_layers else None)
        self.view.update_motion(self.motion_sample,self.model[1],self.hair_layers,self.motion_hair_sample)
        self.gl.queue_render()
        return True

    def draw_profile(self,widget,cr):
        cr.translate(widget.get_allocated_width()/2-30,0)
        points=((50,8,49,22,19,24),(45,3,53,18,18,24),(38,4,58,20,20,24),
                (34,7,56,12,19,24),(38,3,49,23,17,27),(27,2,57,21,18,24))
        cr.set_source_rgb(.82,.89,.94)
        cr.set_line_width(1.35)
        cr.move_to(16,4)
        q=points[self.config.profile]
        cr.curve_to(q[0],q[1],q[2],q[3],q[4],q[5])
        cr.move_to(16,4)
        cr.curve_to(13,12,15,22,17,29)
        cr.stroke()
        return False

    def refresh(self):
        self.lock=True
        active=self.distribution_config or self.config
        for name,scale in self.scales.items():
            values=self.valid_values(name,active)
            selection=getattr(active,name)
            lower,upper=(values[0],values[-1]) if values else (selection,selection)
            scale.get_adjustment().configure(selection,lower,upper,1,1,0)
            scale.set_sensitive(len(values)>1)
        c=self.config
        self.update_height_readout()
        self.bmi_label.set_text(str(c.bmi))
        self.fullness_label.set_text(f'{active.fullness/100:.2f}×')
        self.skin_stretch_label.set_text(f'{active.skin_stretch/100:.2f}×')
        self.muscle_label.set_text(f'{active.muscle/100:.2f}×')
        if self.sex_selected:
            self.sex_buttons[c.sex].set_active(True)
        if self.sex_selected and c.sex=='female':
            for child in self.female.get_children():
                child.show_all()
            self.female.show()
        else:
            self.female.hide()
        total,_,_,_,_,fat,volume,band=masses(c)
        detail=f'{total:.1f} kg estimated mass · {fat:.1f} kg residual fat'
        if c.sex=='female':
            detail+=f'\n{band*100:.0f} cm est. underbust · {volume*1000:.0f} mL per side'
            max_cup=self.max_cup(c)
            if max_cup<25:
                detail+=f'\nCurrent configuration limit {chr(65+int(max_cup))}.'
        self.measure.set_text(detail)
        self.profile_name.set_text(PROFILES[active.profile])
        self.profile_icon.queue_draw()
        self.defaults.set_sensitive(self.sex_selected and c!=self.default_config())
        self.lock=False
        if self.distribution_kind is None:
            self.sync_draft()
        else:
            self.distribution_panels[self.distribution_kind][1].queue_draw()

    def sync_draft(self):
        if self.busy or not self.sex_selected:
            return
        current=self.model is not None and self.model_config==self.config
        self.export.set_sensitive(self.can_export())
        self.set_motion_stages(current)
        if current:
            if self.draft_config is not None:
                self.draft_config=None
                self.motion_key='tpose'
                self.motion_buttons['tpose'].set_active(True)
                self.show_motion(0.)
                self.queue_preview()
            return
        if self.draft_config==self.config:
            return
        self.draft_config=self.config
        self.cancel_skin()
        self.cancel_eyes()
        self.cancel_hair()
        self.stop_motion()
        self.invalidate_preview()
        self.show_draft()
        self.set_status(0,'Live skeleton preview · Build to generate the body')

    def show_draft(self):
        self.view.set_skin(None)
        self.view.set_eyes()
        self.view.set_scalp(None,self.hair_colour)
        c=self.config
        self.view.orbit.height=c.height/100
        self.view.update_layers([(draft_skeleton(c),PALETTE[0],1.)])
        self.empty.hide()
        self.stack.set_visible_child_name('gl')
        self.gl.queue_render()

    def set_status(self,percent,name):
        self.progress.set_fraction(percent/100)
        self.progress.set_text(f'{percent}%')
        self.status.set_text(name)

    def can_export(self):
        return (not self.busy and self.model is not None and self.config==self.model_config
                and self.job is None and self.hair_job is None and self.hair_adjustment is None
                and not self.hair_preview_active and not self.hair_menu and not self.hair_colour_menu
                and self.skin_job is None and self.eye_job is None)

    def set_busy(self,value):
        self.busy=value
        self.home_button.set_sensitive(not value and (not self.job or self.job['mode']!='export'))
        self.sex_row.set_sensitive(not value)
        self.options.set_sensitive(not value)
        if not value:
            self.refresh()
        self.build.set_sensitive(self.sex_selected and not value and self.job is None)
        self.cancel.set_sensitive(value or self.job is not None)
        self.export.set_sensitive(self.can_export())

    def start_build(self,_button=None):
        if not self.sex_selected or self.busy or self.job:
            return
        config=self.config
        if not feasible(config):
            self.refresh()
            self.set_status(0,'The configuration exceeds the body mass or chest envelope limit.')
            return
        self.cancel_skin()
        self.cancel_eyes()
        self.generation=threading.Event()
        token=self.generation
        self.view.orbit.height=config.height/100
        self.cancel_hair()
        self.stop_motion()
        self.motion=None
        self.hair_growth=None
        self.styled_scalp=None
        self.groom=None
        self.hair_layers=[]
        self.hair_applied=self.hair_selected=None
        self.hair_applied_value=None
        self.hair_preview_active=False
        self.hair_colour_menu=False
        self.hair_menu=False
        self.hair_colour_picker.set_sensitive(False)
        self.motion_key='tpose'
        self.motion_vertices=None
        self.show_stage_panel('anatomy')
        self.set_motion_stages(False)
        self.model=None
        self.model_config=None
        self.view.set_skin(None)
        self.view.set_eyes()
        self.stack.set_visible_child_name('gl')
        self.set_busy(True)
        self.set_status(0,'Preparing anatomy')
        self.show_draft()
        def stage(n,label,layers):
            GLib.idle_add(self.show_stage,token,n,label,layers)
            token.wait(.20)
        def go():
            try:
                model=generate(config,stage,token.is_set)
                roots=None
                if model is not None and not token.is_set():
                    model.material_coordinates=material_coordinates(model)
                    model.skin=complexion(model,config,natural_colour(DEFAULT_TONE),0,())
                    model.initial_eye=random.choice(tuple(EYE_COLOURS))
                    model.eye_seed=random.getrandbits(64)
                    model.initial_eye_atlas=eye_atlas(model.initial_eye)
                    GLib.idle_add(self.show_initial_surface,token,model)
                    token.wait(.02)
                    roots=growth_map(model,config.sex)
                GLib.idle_add(self.completed,token,config,model,None,roots)
            except Exception as error:
                GLib.idle_add(self.completed,token,config,None,str(error))
        threading.Thread(target=go,daemon=True).start()

    def show_initial_surface(self,token,model):
        if self.generation is token and not token.is_set():
            self.set_status(92,'Preparing scalp and hair roots')
            self.view.set_skin(model.skin,model[0],None,fine=False)
            self.view.set_eyes(model.material_coordinates,model.initial_eye_atlas)
            self.view.update_layers([((model[0],model[1]),natural_colour(DEFAULT_TONE),1.)])
            self.gl.queue_render()
        return False

    def show_stage(self,token,number,label,layers):
        if self.generation is token and not token.is_set():
            self.set_status(number,label)
            self.view.update_layers(layers)
            self.gl.queue_render()
        return False

    def completed(self,token,config,model,error,roots=None):
        if self.generation is not token:
            return False
        self.generation=None
        if model is not None and not token.is_set():
            self.draft_config=None
            self.model=model
            self.model_config=config
            self.eye_colour_lock=True
            self.eye_choice=model.initial_eye
            self.eye_image=model.initial_eye_atlas
            self.eye_generated=False
            self.eye_custom.set_active(False)
            self.eye_grid.set_sensitive(True)
            self.eye_channels.hide()
            self.eye_channels.set_no_show_all(True)
            self.eye_buttons[self.eye_choice].set_active(True)
            self.generate_eyes_button.set_sensitive(True)
            self.eye_colour_lock=False
            self.hair_colour_state=(False,random.uniform(0,7),75,65)
            self.hair_colour=self.colour_from_state(self.hair_colour_state)
            self.restore_hair_colour_controls(self.hair_colour_state)
            self.reset_skin_for_model()
            self.motion=MotionRig(model,config)
            self.hair_growth=roots
            self.styled_scalp=None
            self.groom=None
            self.build_hair_panel(config.sex)
            self.motion_buttons['tpose'].set_active(True)
            self.set_motion_stages(True)
            self.show_stage_panel('skin')
            adjustment=self.sidebar_scroll.get_vadjustment()
            adjustment.set_value(adjustment.get_lower())
            self.set_status(100,f'{config.height} cm {config.sex} character ready')
        else:
            self.set_status(0,error or 'Build cancelled')
        if self.model is not None:
            self.view.orbit.height=self.model_config.height/100
            self.show_motion(0.)
        else:
            self.show_draft()
        self.set_busy(False)
        self.gl.queue_render()
        if self.model is not None:
            self.queue_preview()
        return False

    def cancel_build(self,_button=None):
        if self.generation:
            self.generation.set()
        if self.job:
            self.job['cancel'].set()
        if self.process and self.process.poll() is None:
            self.process.terminate()

    def close(self,_window):
        self.stop_motion()
        self.cancel_skin()
        self.cancel_eyes()
        self.cancel_build()
        self.motion_executor.shutdown(wait=False,cancel_futures=True)
        self.cancel_hair()
        self.hair_executor.shutdown(wait=False,cancel_futures=True)
        Gtk.main_quit()

    def draw(self,area,_context):
        try:
            error=area.get_error()
            if error:
                raise RuntimeError(str(error))
            scale=area.get_scale_factor()
            width,height=area.get_allocated_width()*scale,area.get_allocated_height()*scale
            self.view.draw(width,height)
            quick=self.quick_preview
            if quick is not None:
                self.quick_preview=None
                if self.job is quick and not quick['cancel'].is_set():
                    data=self.view.snapshot(width,height)
                    GLib.idle_add(self.show_quick_preview,quick,data,width,height)
        except Exception as error:
            if not self.opengl_error:
                self.opengl_error=True
                self.status.set_text(f'OpenGL viewport unavailable: {error}')
        return True

    def camera_keys(self,_widget,event):
        if isinstance(self.get_focus(),Gtk.Entry):
            return False
        up=(Gdk.KEY_Up,Gdk.KEY_KP_Up)
        down=(Gdk.KEY_Down,Gdk.KEY_KP_Down)
        if self.pages.get_visible_child_name()!='editor' or event.keyval not in up+down:
            return False
        orbit=self.view.orbit
        step=orbit.height*.035*(1 if event.keyval in up else -1)
        self.pan_vertical(step)
        self.invalidate_preview()
        self.queue_preview()
        return True

    def pan_vertical(self, step):
        orbit=self.view.orbit
        bound=orbit.height*.75
        orbit.vertical_offset=float(np.clip(orbit.vertical_offset+step,-bound,bound))
        self.stack.set_visible_child_name('gl')
        self.gl.queue_render()

    def mouse_down(self,widget,event):
        if event.button!=1:
            return False
        if self.paint_enabled() and self.paint_at(widget,event):
            self.paint_last=(event.x,event.y)
            return True
        self.drag=(event.x,event.y)
        self.drag_moved=False
        return True

    def mouse_up(self,widget,event):
        if self.hair_adjust_release(widget,event):
            return True
        if event.button==1:
            self.paint_last=None
        if event.button==1 and self.drag is not None:
            self.drag=None
            if self.drag_moved:
                self.drag_moved=False
                self.queue_preview()
        return True

    def mouse_move(self,widget,event):
        if self.hair_adjustment is not None:
            return self.hair_adjust_move(widget,event)
        if self.paint_enabled():
            self.brush_pointer=(widget,event.x,event.y)
            if self.brush_idle is None:
                self.brush_idle=GLib.timeout_add(30,self.refresh_brush)
            if self.paint_last is not None and event.state & Gdk.ModifierType.BUTTON1_MASK:
                if np.hypot(event.x-self.paint_last[0],event.y-self.paint_last[1])>=8:
                    if self.paint_at(widget,event):
                        self.paint_last=(event.x,event.y)
                return True
            if self.drag is None:
                return True
        if self.drag is None or not event.state & Gdk.ModifierType.BUTTON1_MASK:
            return False
        x,y=self.drag
        if (x,y)==(event.x,event.y):
            return True
        self.drag=(event.x,event.y)
        self.drag_moved=True
        self.invalidate_preview()
        orbit=self.view.orbit
        if event.state & Gdk.ModifierType.SHIFT_MASK:
            distance=orbit.zoom*orbit.height/1.62
            visible_height=2*distance*np.tan(np.radians(18.))
            self.pan_vertical((event.y-y)*visible_height/max(self.gl.get_allocated_height(),1))
        else:
            orbit.yaw-=(event.x-x)*.008
            orbit.pitch=float(np.clip(orbit.pitch+(event.y-y)*.008,-1.55,1.55))
            self.stack.set_visible_child_name('gl')
            self.gl.queue_render()
        return True

    def mouse_scroll(self,_widget,event):
        if event.direction==Gdk.ScrollDirection.SMOOTH:
            _,_,step=event.get_scroll_deltas()
        else:
            step=-1 if event.direction==Gdk.ScrollDirection.UP else 1
        if self.paint_enabled() and event.state & Gdk.ModifierType.CONTROL_MASK:
            self.brush_size=int(np.clip(self.brush_size+(1 if step>0 else -1),1,100))
            self.brush_readout.set_text(f'{self.brush_size} cm')
            self.brush_pointer=(_widget,event.x,event.y)
            self.refresh_brush()
            return True
        self.view.orbit.zoom=float(np.clip(self.view.orbit.zoom*1.13**step,.68,12.))
        self.gl.queue_render()
        self.stack.set_visible_child_name('gl')
        self.invalidate_preview()
        self.queue_preview()
        return True

    def invalidate_preview(self):
        self.quick_preview=None
        if self.preview_job is not None:
            GLib.source_remove(self.preview_job)
            self.preview_job=None
        if self.job and self.job['mode']=='render' and not self.job['cancel'].is_set():
            self.cancel_build()

    def queue_preview(self):
        if (self.view_mode!='path' or self.pages.get_visible_child_name()!='editor' or self.busy
                or self.model is None or self.model_config!=self.config
                or self.hair_job is not None or self.hair_adjustment is not None or self.hair_preview_active
                or self.skin_job is not None or self.eye_job is not None or (self.stage_key=='skin' and not self.skin_generated) or self.paint_enabled()
                or self.motion_timer is not None or self.motion_job is not None):
            return
        if self.preview_job is not None:
            GLib.source_remove(self.preview_job)
        self.preview_job=GLib.timeout_add(110,self.start_preview)

    def start_preview(self):
        self.preview_job=None
        if (self.view_mode=='path' and self.model is not None and (self.skin_generated or self.stage_key!='skin')
                and self.eye_job is None and self.skin_job is None and self.hair_job is None and not self.hair_preview_active and not self.paint_enabled() and self.model_config==self.config and self.motion_timer is None and self.motion_job is None):
            if self.drag_moved or self.job:
                self.queue_preview()
            else:
                self.start_blender('render')
        return False

    def choose_export(self,_button):
        dialog=Gtk.FileChooserDialog(title='Export Blender scene',parent=self,
                                     action=Gtk.FileChooserAction.SAVE)
        dialog.add_buttons('_Cancel',Gtk.ResponseType.CANCEL,'_Export',Gtk.ResponseType.ACCEPT)
        dialog.set_current_name('Wallaby Char.blend')
        dialog.set_do_overwrite_confirmation(True)
        if dialog.run()==Gtk.ResponseType.ACCEPT:
            dest=Path(dialog.get_filename())
            if dest.suffix.lower()!='.blend':
                dest=dest.with_suffix('.blend')
                if dest.exists():
                    prompt=Gtk.MessageDialog(transient_for=self,modal=True,
                        message_type=Gtk.MessageType.QUESTION,buttons=Gtk.ButtonsType.YES_NO,
                        text=f'Replace {dest.name}?')
                    accepted=prompt.run()==Gtk.ResponseType.YES
                    prompt.destroy()
                    if not accepted:
                        dialog.destroy()
                        return
            self.start_blender('export',dest)
        dialog.destroy()

    @staticmethod
    def blender():
        override=os.environ.get('WALLABY_BLENDER')
        if override:
            return override
        snap=Path('/snap/blender/current/blender')
        exe=shutil.which('blender')
        if snap.is_file() and (not exe or exe.startswith('/snap/')):
            return str(snap)
        return exe

    def start_blender(self,mode,dest=None):
        binary=self.blender()
        if not binary:
            self.stack.set_visible_child_name('gl')
            self.status.set_text('Install Blender for Cycles preview and .blend export.')
            return
        job={'mode':mode,'cancel':threading.Event(),'shown':0}
        self.job=job
        if mode=='render':
            self.quick_preview=job
            self.gl.queue_render()
        self.set_busy(False)
        self.status.set_text('Rendering Cycles preview…' if mode=='render' else 'Exporting Blender scene…')
        v,f,uv,joints,weights=self.model
        if mode=='render' and self.motion_vertices is not None:
            v=self.motion_vertices
        model_config=self.model_config
        skin=self.model.skin
        skin_detail=self.skin_detail
        preview_freckles=preview_tile() if skin_detail is None and self.skin_rest is not None and self.skin_rest.shape[1]==4 and self.skin_rest[:,3].any() else None
        material_coords=self.model.material_coordinates
        material_regions=self.model.material_regions
        eye_image=self.eye_image
        rest_skin=self.model[0]
        skin_mask=self.skin_rest[:,3] if self.skin_rest is not None and self.skin_rest.shape[1]==4 else None
        hair_layers=tuple(self.hair_layers)
        export_style=((self.groom.definition or self.groom.style) if mode=='export'
                      and self.groom is not None else None)
        growth=self.hair_growth
        hair_value=self.groom.value if self.groom is not None else None
        finish=self.groom.finish if self.hair_layers else None
        tint=self.hair_colour
        scalp=self.view.scalp
        target,eye=self.view.orbit.target_and_eye()
        width=max(1,self.stack.get_allocated_width())
        height=max(1,self.stack.get_allocated_height())
        ratio=min(720/max(width,height),1.)
        resolution=[max(64,int(width*ratio)),max(64,int(height*ratio))]
        def go():
            result,error=None,None
            try:
                with tempfile.TemporaryDirectory(dir=self.temp.name) as job_dir:
                    folder=Path(job_dir)
                    mesh=folder/'mesh.npz'
                    payload={'vertices':v,'faces':f,'skin':skin,'skin_rest':rest_skin}
                    payload['material_coordinates']=material_coords
                    payload['material_regions']=material_regions
                    if eye_image is not None:
                        payload['eye_atlas']=eye_image
                    if skin_detail is not None:
                        payload['skin_detail']=skin_detail
                    if skin_mask is not None:
                        payload['skin_mask']=skin_mask
                    if preview_freckles is not None:
                        payload['preview_freckles']=preview_freckles
                    if scalp is not None:
                        payload.update(scalp_atlas=scalp.image,scalp_coordinates=scalp.coordinates)
                    if mode=='export':
                        payload.update(uv=uv,weights=weights)
                    layers=hair_layers
                    if export_style is not None:
                        neutral_groom=Groom(growth,export_style,hair_value)
                        neutral_groom.finish=finish
                        layers=neutral_groom.advance(vertex_data(v,f))
                        if layers:
                            layers[0]=(layers[0][0],tint,layers[0][2])
                    if layers and finish is not None:
                        payload.update(hair_atlas=finish.atlas,hair_uv=finish.uv)
                    for index,((points,triangles),_,_) in enumerate(layers):
                        payload[f'hair_vertices_{index}']=points
                        payload[f'hair_faces_{index}']=triangles
                    np.savez(mesh,**payload)
                    output=folder/('view.png' if mode=='render' else 'export.blend')
                    info={'mesh':str(mesh),'output':str(output),'hdri':str(ASSETS/'studio.hdr'),
                          'config':asdict(model_config),'eye':eye.tolist(),'target':target.tolist(),
                           'resolution':resolution,'scalp_colour':tint,'hair':[(rgb,alpha) for _,rgb,alpha in layers],
                          'joints':{k:[p,a.tolist(),b.tolist(),radius] for k,(p,a,b,radius) in joints.items()}}
                    path=folder/'job.json'
                    path.write_text(json.dumps(info))
                    with (folder/'blender.log').open('wb') as log:
                        if job['cancel'].is_set():
                            return
                        self.process=subprocess.Popen([binary,'-b','-t','2','--python-exit-code','10',
                            '-P',str(Path(__file__).with_name('blender_worker.py')),'--',mode,str(path)],
                            stdout=log,stderr=subprocess.STDOUT)
                        if job['cancel'].is_set() and self.process.poll() is None:
                            self.process.terminate()
                        if mode=='render':
                            self.stream_preview(job,folder)
                        code=self.process.wait()
                        self.process=None
                    if job['cancel'].is_set():
                        return
                    if code or not output.is_file():
                        message=(folder/'blender.log').read_text(errors='replace')
                        raise RuntimeError(message.strip()[-500:])
                    if mode=='render':
                        cached=Path(self.temp.name)/'preview.png'
                        os.replace(output,cached)
                        result=cached
                    else:
                        with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.wallaby-export-') as staging:
                            partial=Path(staging)/dest.name
                            shutil.copyfile(output,partial)
                            os.replace(partial,dest)
                        result=dest
            except Exception as problem:
                error=str(problem)
            finally:
                if job['cancel'].is_set():
                    result,error=None,None
                GLib.idle_add(self.blender_done,job,result,error)
        threading.Thread(target=go,daemon=True).start()

    def stream_preview(self,job,folder):
        for samples in (1,4):
            image=folder/f'preview-{samples}.png'
            while self.process.poll() is None and not image.is_file():
                if job['cancel'].wait(.08):
                    return
            if image.is_file() and not job['cancel'].is_set():
                GLib.idle_add(self.show_preview_pass,job,image.read_bytes(),samples)

    def show_quick_preview(self,job,data,width,height):
        if self.job is job and not job['cancel'].is_set() and not job['shown']:
            image=GdkPixbuf.Pixbuf.new_from_bytes(GLib.Bytes.new(data),GdkPixbuf.Colorspace.RGB,
                                                  True,8,width,height,width*4)
            low=min(48/width,48/height)
            image=image.scale_simple(max(1,round(width*low)),max(1,round(height*low)),
                                     GdkPixbuf.InterpType.BILINEAR)
            image=image.scale_simple(self.stack.get_allocated_width(),
                                     self.stack.get_allocated_height(),GdkPixbuf.InterpType.BILINEAR)
            self.image.set_from_pixbuf(image)
            self.stack.set_visible_child_name('preview')
            self.status.set_text('Preparing Cycles · blurred viewport preview')
        return False

    def show_preview_pass(self,job,data,samples):
        if (self.job is job and not job['cancel'].is_set()
                and self.view_mode=='path' and not self.hair_preview_active and not self.drag_moved):
            job['shown']=samples
            decoder=GdkPixbuf.PixbufLoader.new_with_type('png')
            decoder.write(data)
            decoder.close()
            pix=decoder.get_pixbuf()
            scale=min(self.stack.get_allocated_width()/pix.get_width(),
                      self.stack.get_allocated_height()/pix.get_height())
            pix=pix.scale_simple(max(1,round(pix.get_width()*scale)),
                                 max(1,round(pix.get_height()*scale)),
                                 GdkPixbuf.InterpType.BILINEAR)
            self.image.set_from_pixbuf(pix)
            self.stack.set_visible_child_name('preview')
            self.status.set_text(f'Cycles preview · {samples} of 16 samples')
        return False

    def blender_done(self,job,result,error):
        if self.job is not job:
            return False
        self.job=None
        self.set_busy(False)
        if error:
            self.status.set_text('Blender operation failed.')
            dialog=Gtk.MessageDialog(transient_for=self,modal=True,
                message_type=Gtk.MessageType.ERROR,buttons=Gtk.ButtonsType.CLOSE,
                text='Blender operation failed')
            dialog.format_secondary_text(error)
            dialog.run()
            dialog.destroy()
        elif result is not None and job['mode']=='render':
            if self.view_mode=='path' and not self.hair_preview_active and not self.drag_moved:
                pix=GdkPixbuf.Pixbuf.new_from_file_at_scale(str(result),self.stack.get_allocated_width(),
                                                           self.stack.get_allocated_height(),True)
                self.image.set_from_pixbuf(pix)
                self.stack.set_visible_child_name('preview')
                self.status.set_text('Cycles preview · drag to orbit')
        elif result is not None:
            self.status.set_text(f'Exported {result.name}')
        elif job['mode']!='render':
            self.status.set_text('Cancelled')
        return False

def main():
    window=Builder()
    window.show_all()
    window.refresh()
    Gtk.main()

if __name__=='__main__':
    main()
