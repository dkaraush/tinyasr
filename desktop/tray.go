package main

import (
	"context"
	"fmt"
	"os/exec"
	"sync"
	"time"

	"github.com/godbus/dbus/v5"
	"github.com/godbus/dbus/v5/introspect"
	"github.com/godbus/dbus/v5/prop"
)

const (
	sniPath      = "/StatusNotifierItem"
	sniInterface = "org.kde.StatusNotifierItem"
	menuPath     = "/MenuBar"
	menuIface    = "com.canonical.dbusmenu"
	watcherDest  = "org.kde.StatusNotifierWatcher"
	watcherPath  = "/StatusNotifierWatcher"
)

type sniPixmap struct {
	Width  int32
	Height int32
	Data   []byte
}

type sniToolTip struct {
	IconName    string
	IconPixmap  []sniPixmap
	Title       string
	Description string
}

type menuItem struct {
	ID       int32
	Props    map[string]dbus.Variant
	Children []dbus.Variant
}

type menuGroupProps struct {
	ID    int32
	Props map[string]dbus.Variant
}

type menuEvent struct {
	ID        int32
	EventID   string
	Data      dbus.Variant
	Timestamp uint32
}

type trayApp struct {
	conn *dbus.Conn
	rec  *Recorder
	url  string

	mu       sync.Mutex
	sniProps *prop.Properties
	menuProp *prop.Properties
	revision uint32
	state    string
}

func openDesktopTarget(target string) {
	go func() {
		_ = exec.Command("xdg-open", target).Start()
	}()
}

func (t *trayApp) Activate(x, y int32) *dbus.Error {
	openDesktopTarget(t.url)
	return nil
}

func (t *trayApp) SecondaryActivate(x, y int32) *dbus.Error {
	go t.toggleRecording()
	return nil
}

func (t *trayApp) XAyatanaSecondaryActivate(timestamp uint32) *dbus.Error {
	go t.toggleRecording()
	return nil
}

func (t *trayApp) ContextMenu(x, y int32) *dbus.Error {
	return nil
}

func (t *trayApp) Scroll(delta int32, orientation string) *dbus.Error {
	return nil
}

func (t *trayApp) toggleRecording() {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	_, _ = t.rec.Toggle(ctx, StartRequest{})
}

func (t *trayApp) buildMenuLayout() menuItem {
	snap := t.rec.Status()
	toggleLabel := "● Start Recording"
	toggleEnabled := true
	switch snap.State {
	case StateRecording:
		toggleLabel = "■ Stop Recording"
	case StateFinalizing:
		toggleLabel = "Saving…"
		toggleEnabled = false
	}
	return menuItem{
		ID:    0,
		Props: map[string]dbus.Variant{},
		Children: []dbus.Variant{
			dbus.MakeVariant(menuItem{
				ID: 1,
				Props: map[string]dbus.Variant{
					"label":   dbus.MakeVariant(toggleLabel),
					"enabled": dbus.MakeVariant(toggleEnabled),
					"visible": dbus.MakeVariant(true),
				},
			}),
			dbus.MakeVariant(menuItem{
				ID: 2,
				Props: map[string]dbus.Variant{
					"type": dbus.MakeVariant("separator"),
				},
			}),
			dbus.MakeVariant(menuItem{
				ID: 3,
				Props: map[string]dbus.Variant{
					"label":   dbus.MakeVariant("Open Control UI"),
					"enabled": dbus.MakeVariant(true),
					"visible": dbus.MakeVariant(true),
				},
			}),
			dbus.MakeVariant(menuItem{
				ID: 4,
				Props: map[string]dbus.Variant{
					"label":   dbus.MakeVariant("Open Notes Folder"),
					"enabled": dbus.MakeVariant(true),
					"visible": dbus.MakeVariant(true),
				},
			}),
		},
	}
}

func (t *trayApp) GetLayout(parentID int32, recursionDepth int32, propertyNames []string) (uint32, menuItem, *dbus.Error) {
	t.mu.Lock()
	rev := t.revision
	t.mu.Unlock()
	layout := t.buildMenuLayout()
	if parentID != 0 {
		return rev, menuItem{ID: parentID, Props: map[string]dbus.Variant{}}, nil
	}
	return rev, layout, nil
}

func (t *trayApp) GetGroupProperties(ids []int32, propertyNames []string) ([]menuGroupProps, *dbus.Error) {
	layout := t.buildMenuLayout()
	out := make([]menuGroupProps, 0, len(ids))
	for _, want := range ids {
		if want == 0 {
			out = append(out, menuGroupProps{ID: 0, Props: map[string]dbus.Variant{}})
			continue
		}
		for _, childVar := range layout.Children {
			item, ok := childVar.Value().(menuItem)
			if ok && item.ID == want {
				out = append(out, menuGroupProps{ID: item.ID, Props: item.Props})
			}
		}
	}
	return out, nil
}

func (t *trayApp) GetProperty(id int32, name string) (dbus.Variant, *dbus.Error) {
	layout := t.buildMenuLayout()
	for _, childVar := range layout.Children {
		item, ok := childVar.Value().(menuItem)
		if ok && item.ID == id {
			if v, exists := item.Props[name]; exists {
				return v, nil
			}
		}
	}
	return dbus.MakeVariant(""), nil
}

func (t *trayApp) Event(id int32, eventID string, data dbus.Variant, timestamp uint32) *dbus.Error {
	if eventID != "clicked" {
		return nil
	}
	switch id {
	case 1:
		go t.toggleRecording()
	case 3:
		openDesktopTarget(t.url)
	case 4:
		openDesktopTarget(t.rec.GetConfig().NotesDir)
	}
	return nil
}

func (t *trayApp) EventGroup(events []menuEvent) ([]int32, *dbus.Error) {
	for _, ev := range events {
		_ = t.Event(ev.ID, ev.EventID, ev.Data, ev.Timestamp)
	}
	return []int32{}, nil
}

func (t *trayApp) AboutToShow(id int32) (bool, *dbus.Error) {
	return true, nil
}

func (t *trayApp) AboutToShowGroup(ids []int32) ([]int32, []int32, *dbus.Error) {
	return ids, []int32{}, nil
}

func iconAndLabelFor(snap StatusSnapshot) (icon, label, desc string) {
	switch snap.State {
	case StateRecording:
		ts := formatTimestamp(snap.ElapsedSec)
		lang := snap.Lang
		if lang == "" {
			lang = snap.RequestedLang
		}
		rss := ""
		if snap.WorkerRSSKB > 0 {
			rss = fmt.Sprintf(" · Mi A2 %.1f MB", float64(snap.WorkerRSSKB)/1024.0)
		}
		return "media-record", "REC " + ts, fmt.Sprintf("Recording %s (%s%s)", ts, lang, rss)
	case StateFinalizing:
		return "emblem-synchronizing-symbolic", "SAVING", "Finalizing transcript and audio…"
	default:
		return "audio-input-microphone-symbolic", "", "Idle — click to open UI, middle-click or menu to record"
	}
}

func (t *trayApp) updateFromSnapshot(snap StatusSnapshot) {
	icon, label, desc := iconAndLabelFor(snap)
	tip := sniToolTip{
		IconName:    icon,
		IconPixmap:  []sniPixmap{},
		Title:       "tinyasr-note",
		Description: desc,
	}

	t.mu.Lock()
	stateChanged := t.state != snap.State
	t.state = snap.State
	t.sniProps.SetMust(sniInterface, "IconName", icon)
	t.sniProps.SetMust(sniInterface, "XAyatanaLabel", label)
	t.sniProps.SetMust(sniInterface, "ToolTip", tip)
	var rev uint32
	if stateChanged {
		t.revision++
		rev = t.revision
	}
	t.mu.Unlock()

	_ = t.conn.Emit(sniPath, sniInterface+".NewIcon")
	_ = t.conn.Emit(sniPath, sniInterface+".NewToolTip")
	_ = t.conn.Emit(sniPath, sniInterface+".XAyatanaNewLabel", label, "REC 00:00:00")
	if stateChanged {
		_ = t.conn.Emit(menuPath, menuIface+".LayoutUpdated", rev, int32(0))
	}
}

const sniIntrospectXML = `
<node>
  <interface name="org.kde.StatusNotifierItem">
    <method name="ContextMenu"><arg name="x" type="i" direction="in"/><arg name="y" type="i" direction="in"/></method>
    <method name="Activate"><arg name="x" type="i" direction="in"/><arg name="y" type="i" direction="in"/></method>
    <method name="SecondaryActivate"><arg name="x" type="i" direction="in"/><arg name="y" type="i" direction="in"/></method>
    <method name="XAyatanaSecondaryActivate"><arg name="timestamp" type="u" direction="in"/></method>
    <method name="Scroll"><arg name="delta" type="i" direction="in"/><arg name="orientation" type="s" direction="in"/></method>
    <signal name="NewTitle"/>
    <signal name="NewIcon"/>
    <signal name="NewToolTip"/>
    <signal name="NewStatus"><arg name="status" type="s"/></signal>
    <signal name="XAyatanaNewLabel"><arg name="label" type="s"/><arg name="guide" type="s"/></signal>
    <property name="Category" type="s" access="read"/>
    <property name="Id" type="s" access="read"/>
    <property name="Title" type="s" access="read"/>
    <property name="Status" type="s" access="read"/>
    <property name="IconName" type="s" access="read"/>
    <property name="IconThemePath" type="s" access="read"/>
    <property name="Menu" type="o" access="read"/>
    <property name="ItemIsMenu" type="b" access="read"/>
    <property name="XAyatanaLabel" type="s" access="read"/>
    <property name="XAyatanaLabelGuide" type="s" access="read"/>
    <property name="ToolTip" type="(sa(iiay)ss)" access="read"/>
  </interface>` + introspect.IntrospectDataString + `</node>`

const menuIntrospectXML = `
<node>
  <interface name="com.canonical.dbusmenu">
    <method name="GetLayout">
      <arg name="parentId" type="i" direction="in"/>
      <arg name="recursionDepth" type="i" direction="in"/>
      <arg name="propertyNames" type="as" direction="in"/>
      <arg name="revision" type="u" direction="out"/>
      <arg name="layout" type="(ia{sv}av)" direction="out"/>
    </method>
    <method name="GetGroupProperties">
      <arg name="ids" type="ai" direction="in"/>
      <arg name="propertyNames" type="as" direction="in"/>
      <arg name="properties" type="a(ia{sv})" direction="out"/>
    </method>
    <method name="GetProperty">
      <arg name="id" type="i" direction="in"/>
      <arg name="name" type="s" direction="in"/>
      <arg name="value" type="v" direction="out"/>
    </method>
    <method name="Event">
      <arg name="id" type="i" direction="in"/>
      <arg name="eventId" type="s" direction="in"/>
      <arg name="data" type="v" direction="in"/>
      <arg name="timestamp" type="u" direction="in"/>
    </method>
    <method name="EventGroup">
      <arg name="events" type="a(isvu)" direction="in"/>
      <arg name="idErrors" type="ai" direction="out"/>
    </method>
    <method name="AboutToShow">
      <arg name="id" type="i" direction="in"/>
      <arg name="needUpdate" type="b" direction="out"/>
    </method>
    <method name="AboutToShowGroup">
      <arg name="ids" type="ai" direction="in"/>
      <arg name="updatesNeeded" type="ai" direction="out"/>
      <arg name="idErrors" type="ai" direction="out"/>
    </method>
    <signal name="LayoutUpdated">
      <arg name="revision" type="u"/>
      <arg name="parent" type="i"/>
    </signal>
    <property name="Version" type="u" access="read"/>
    <property name="TextDirection" type="s" access="read"/>
    <property name="Status" type="s" access="read"/>
    <property name="IconThemePath" type="as" access="read"/>
  </interface>` + introspect.IntrospectDataString + `</node>`

// StartTray exports a GNOME/KDE StatusNotifierItem tray icon inside the current process.
// If no session D-Bus is available (e.g. headless), it returns nil without failing the daemon.
func StartTray(rec *Recorder) error {
	conn, err := dbus.SessionBus()
	if err != nil {
		fmt.Printf("tray disabled (no session D-Bus): %v\n", err)
		return nil
	}

	t := &trayApp{
		conn:     conn,
		rec:      rec,
		url:      apiBaseURL(rec.GetConfig()),
		revision: 1,
		state:    StateIdle,
	}

	snap := rec.Status()
	icon, label, desc := iconAndLabelFor(snap)
	sniSpec := prop.Map{
		sniInterface: {
			"Category":           {Value: "ApplicationStatus"},
			"Id":                 {Value: "tinyasr-note"},
			"Title":              {Value: "tinyasr-note"},
			"Status":             {Value: "Active"},
			"IconName":           {Value: icon},
			"IconThemePath":      {Value: ""},
			"Menu":               {Value: dbus.ObjectPath(menuPath)},
			"ItemIsMenu":         {Value: false},
			"XAyatanaLabel":      {Value: label},
			"XAyatanaLabelGuide": {Value: "REC 00:00:00"},
			"ToolTip": {Value: sniToolTip{
				IconName:    icon,
				IconPixmap:  []sniPixmap{},
				Title:       "tinyasr-note",
				Description: desc,
			}},
		},
	}
	menuSpec := prop.Map{
		menuIface: {
			"Version":       {Value: uint32(3)},
			"TextDirection": {Value: "ltr"},
			"Status":        {Value: "normal"},
			"IconThemePath": {Value: []string{}},
		},
	}

	if err := conn.Export(t, sniPath, sniInterface); err != nil {
		return fmt.Errorf("export SNI: %w", err)
	}
	if err := conn.Export(introspect.Introspectable(sniIntrospectXML), sniPath, "org.freedesktop.DBus.Introspectable"); err != nil {
		return fmt.Errorf("export SNI introspect: %w", err)
	}
	sniProps, err := prop.Export(conn, sniPath, sniSpec)
	if err != nil {
		return fmt.Errorf("export SNI props: %w", err)
	}
	t.sniProps = sniProps

	if err := conn.Export(t, menuPath, menuIface); err != nil {
		return fmt.Errorf("export dbusmenu: %w", err)
	}
	if err := conn.Export(introspect.Introspectable(menuIntrospectXML), menuPath, "org.freedesktop.DBus.Introspectable"); err != nil {
		return fmt.Errorf("export dbusmenu introspect: %w", err)
	}
	menuProps, err := prop.Export(conn, menuPath, menuSpec)
	if err != nil {
		return fmt.Errorf("export dbusmenu props: %w", err)
	}
	t.menuProp = menuProps

	watcher := conn.Object(watcherDest, watcherPath)
	if call := watcher.Call(watcherDest+".RegisterStatusNotifierItem", 0, sniPath); call.Err != nil {
		fmt.Printf("tray registration warning: %v\n", call.Err)
	} else {
		fmt.Println("GNOME top-bar tray indicator active (tinyasr-note)")
	}

	ch := rec.Subscribe()
	go func() {
		defer rec.Unsubscribe(ch)
		var ticker *time.Ticker
		var tickCh <-chan time.Time
		stopTicker := func() {
			if ticker != nil {
				ticker.Stop()
				ticker = nil
				tickCh = nil
			}
		}
		defer stopTicker()

		for {
			select {
			case <-ch:
				cur := rec.Status()
				t.updateFromSnapshot(cur)
				if cur.State == StateRecording {
					if ticker == nil {
						ticker = time.NewTicker(time.Second)
						tickCh = ticker.C
					}
				} else {
					stopTicker()
				}
			case <-tickCh:
				cur := rec.Status()
				if cur.State == StateRecording {
					t.updateFromSnapshot(cur)
				} else {
					stopTicker()
				}
			}
		}
	}()

	return nil
}
