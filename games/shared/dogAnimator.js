// DogAnimator: shared runtime for the v5 Doggos clip library (three.js 0.160, ES module).
//
//   import { DogAnimator } from '../shared/dogAnimator.js';
//   const a = new DogAnimator(model, gltf.animations, { dog: 'gus' });
//   a.play('RideIdle');            // base state, crossfaded
//   a.setLean(-1..1);              // additive lean (-1 = left, +1 = right)
//   a.setBrace(0..1); a.setTuck(0..1);
//   a.play('Move'); a.setSpeed(v); // locomotion blend Idle/Walk/Trot/Run, foot-synced to v (world units/s)
//   a.trigger('Howl');             // one-shot; upper-body only while riding
//   a.lookAt(worldVec3 | null);    // clamped, smoothed head/neck aim
//   a.update(dt);                  // or a.update(dt, { velocity, accel }) in world units
//
// Layers, in evaluation order: base clips (crossfaded) -> additive lean/brace/tuck -> one-shot
// triggers (full body, or masked to the upper body) -> look-at -> spring secondary motion on the
// ears, jowls and tail driven by the model's own acceleration (critically damped by default).
import * as THREE from 'three';

const norm = s => String(s).replace(/[^A-Za-z0-9_]/g, '');   // GLTFLoader strips '.' from node names
const UPPER = ['chest', 'neck', 'head', 'earL', 'earR', 'jowlL', 'jowlR', 'tail0', 'tail1', 'tail2', 'tail3'];
const LEG = /^[fh]leg_/;
const LOCO = ['Idle', 'Walk', 'Trot', 'Run'];
const ADDITIVE = { lean: ['LeanLeft', 'LeanRight'], brace: ['Brace'], tuck: ['Tuck'] };
const FPS = 24;

// Per-dog defaults.  stiffness in 1/s^2, damping as a ratio (1 = critical), gains in rad per
// (body-length/s^2) for accel and per (body-length/s) for drag, max in radians.
export const DOG_PRESETS = {
  gus: {
    fade: 0.25,
    springs: {
      ear:  { stiffness: 40,  damping: 1.0, accel: 0.050, drag: 0.030, max: 0.95, lift: 0.6 },
      jowl: { stiffness: 70,  damping: 1.0, accel: 0.040, drag: 0.020, max: 0.6, lift: 0.4 },
      tail: { stiffness: 55,  damping: 1.0, accel: 0.030, drag: 0.025, max: 0.7, lift: 0.3 },
    },
    look: { maxYaw: 1.1, maxPitch: 0.55, neckShare: 0.35, stiffness: 45 },
  },
  winnie: {
    fade: 0.16,
    springs: {
      ear:  { stiffness: 260, damping: 1.0, accel: 0.010, drag: 0.012, max: 0.35, lift: 0.0 },
      tail: { stiffness: 110, damping: 1.0, accel: 0.025, drag: 0.020, max: 0.6, lift: 0.2 },
    },
    look: { maxYaw: 1.2, maxPitch: 0.6, neckShare: 0.3, stiffness: 90 },
  },
  flynn: {
    fade: 0.4,
    springs: {
      ear:  { stiffness: 30,  damping: 1.0, accel: 0.045, drag: 0.025, max: 0.85, lift: 0.5 },
      tail: { stiffness: 40,  damping: 1.0, accel: 0.025, drag: 0.015, max: 0.5, lift: 0.1 },
    },
    look: { maxYaw: 0.9, maxPitch: 0.45, neckShare: 0.4, stiffness: 25 },
  },
};

// Used when a GLB carries no scene.extras.dogAnim (it always should for v5 files).
const FALLBACK_META = {
  Sit: { next: 'SitIdle' }, LieDown: { next: 'Nap' }, Jump: { hold: true, events: { takeoff: 0.375 } },
  Howl: { mask: 'upper' }, LeanLeft: { additive: true }, LeanRight: { additive: true },
  Brace: { additive: true }, Tuck: { additive: true },
};

const _v = new THREE.Vector3(), _v2 = new THREE.Vector3(), _v3 = new THREE.Vector3();
const _q = new THREE.Quaternion(), _q2 = new THREE.Quaternion(), _q3 = new THREE.Quaternion();
const _m = new THREE.Matrix4();
const Y = new THREE.Vector3(0, 1, 0);

function merge(a, b) {
  const out = Array.isArray(a) ? [...a] : { ...a };
  for (const [k, v] of Object.entries(b || {})) {
    out[k] = v && typeof v === 'object' && !Array.isArray(v) && !(v instanceof THREE.Object3D) && a && typeof a[k] === 'object'
      ? merge(a[k], v) : v;
  }
  return out;
}

function filterClip(clip, keep, suffix) {
  const tracks = clip.tracks.filter(t => keep(t.name.split('.')[0], t.name.split('.').pop()));
  return new THREE.AnimationClip(clip.name + suffix, clip.duration, tracks, clip.blendMode);
}

// critically damped (for damping=1) spring step on a scalar or vector state
function springStep(state, target, k, zeta, dt) {
  const c = 2 * zeta * Math.sqrt(k);
  const n = Math.max(1, Math.ceil(dt / (1 / 120)));
  const h = dt / n;
  for (let i = 0; i < n; i++) {
    _v3.copy(target).sub(state.x).multiplyScalar(k).addScaledVector(state.v, -c);
    state.v.addScaledVector(_v3, h);
    state.x.addScaledVector(state.v, h);
  }
}

export class DogAnimator {
  constructor(model, animations, opts = {}) {
    this.model = model;
    this.dog = String(opts.dog || 'gus').toLowerCase();
    this.cfg = merge(DOG_PRESETS[this.dog] || DOG_PRESETS.gus, opts);
    const ud = model.userData && model.userData.dogAnim;
    this.meta = merge(FALLBACK_META, (ud && ud.clips) || {});
    this.clips = {};
    for (const c of animations) this.clips[c.name] = c;
    this.bones = {};
    model.traverse(o => { if (o.isBone) this.bones[norm(o.name)] = o; });
    // Bones edited after the mixer (overlay, look-at, springs). three's PropertyMixer skips writing a
    // binding whose value hasn't changed since last frame, so those edits would accumulate on bones that
    // a clip holds still (e.g. RideIdle's neck) unless we put back the mixer's output before each update.
    this._post = UPPER.map(n => this.bones[n]).filter(Boolean);
    this._postRest = null;
    this.mixer = new THREE.AnimationMixer(model);
    this.overlayMixer = new THREE.AnimationMixer(model);
    this.listeners = {};
    this.weights = new Map();          // action -> { w, target, rate }
    this.base = null;                  // { name, action } or { name: 'Move' }
    this.trig = null;                  // active full-body one-shot
    this.overlay = null;               // active masked one-shot
    this.speed = 0;
    this.phase = 0;
    this.lean = 0; this.leanTarget = 0;
    this.brace = 0; this.braceTarget = 0;
    this.tuck = 0; this.tuckTarget = 0;
    this.look = { target: null, weight: 0, want: 0, yaw: { x: new THREE.Vector3(), v: new THREE.Vector3() } };
    this.motion = { init: false, p: new THREE.Vector3(), v: new THREE.Vector3(), a: new THREE.Vector3() };

    // additive pose layers: each clip in a full-body and a no-legs (on-foot) flavour, parked at its end pose
    this.additive = {};
    for (const [layer, names] of Object.entries(ADDITIVE)) {
      for (const n of names) {
        const clip = this.clips[n];
        if (!clip) continue;
        const add = THREE.AnimationUtils.makeClipAdditive(clip.clone(), 0, undefined, FPS);
        const body = filterClip(add, b => !LEG.test(b) && b !== 'hips', ':body');
        body.blendMode = THREE.AdditiveAnimationBlendMode;
        const mk = c => {
          const a = this.mixer.clipAction(c);
          a.blendMode = THREE.AdditiveAnimationBlendMode;
          a.setLoop(THREE.LoopOnce, 0);
          a.clampWhenFinished = true;
          a.play();
          a.time = c.duration;
          a.paused = true;
          a.setEffectiveWeight(0);
          return a;
        };
        this.additive[n] = { layer, full: mk(add), body: mk(body) };
      }
    }
    // springs: ears, jowls, tail segments
    this.springs = [];
    const add = (name, kind, scale = 1, kscale = 1) => {
      const bone = this.bones[name];
      const p = this.cfg.springs && this.cfg.springs[kind];
      if (!bone || !p) return;
      this.springs.push({ bone, kind, p, scale, kscale, x: new THREE.Vector3(), v: new THREE.Vector3() });
    };
    add('earL', 'ear'); add('earR', 'ear'); add('jowlL', 'jowl'); add('jowlR', 'jowl');
    [1, 0.7, 0.6, 0.5].forEach((s, i) => add('tail' + i, 'tail', s, 1 - 0.18 * i));
    // snout pitch in the bind pose: look-at pitch limits are measured from here
    if (this.bones.head) {
      model.updateMatrixWorld(true);
      model.getWorldQuaternion(_q);
      this.bones.head.getWorldQuaternion(_q2);
      _v.copy(Y).applyQuaternion(_q2).applyQuaternion(_q.invert());
      this._restPitch = Math.atan2(_v.y, Math.hypot(_v.x, _v.z));
    }
    this.play(opts.initial || 'Idle', { fade: 0 });
  }

  // ------------------------------------------------------------------ public API
  get clipNames() { return Object.keys(this.clips); }
  on(event, fn) { (this.listeners[event] ||= []).push(fn); return this; }
  emit(event, data) { for (const fn of this.listeners[event] || []) fn(data); }
  strideSpeed(name) { return (this.meta[name] && this.meta[name].strideSpeed) || 0; }
  get riding() { return !!(this.base && /^Ride/.test(this.base.name)); }

  /** Play a looping/base state. name may be any clip or 'Move' (speed-driven locomotion). */
  play(name, { fade = this.cfg.fade, timeScale = 1 } = {}) {
    if (this.base && this.base.name === name) return this;
    if (name !== 'Move' && !this.clips[name]) { console.warn('DogAnimator: no clip', name); return this; }
    this._fadeBaseOut(fade);
    if (name === 'Move') {
      this.base = { name };
      this.phase = 0;
      for (const n of LOCO) if (this.clips[n]) {
        const a = this.mixer.clipAction(this.clips[n]);
        a.reset().play();
        a.timeScale = 0;
        this._weight(a, this.trig ? 0 : 1, fade, true);
      }
    } else {
      const a = this.mixer.clipAction(this.clips[name]);
      const m = this.meta[name] || {};
      a.reset();
      a.setLoop(m.loop === false ? THREE.LoopOnce : THREE.LoopRepeat, Infinity);
      a.clampWhenFinished = true;
      a.timeScale = timeScale;
      a.play();
      this._weight(a, this.trig ? 0 : 1, fade, true);
      this.base = { name, action: a };
    }
    return this;
  }

  /** One-shot clip.  opts.mask: 'full' | 'upper' (default: upper while riding, else full). */
  trigger(name, opts = {}) {
    const clip = this.clips[name];
    if (!clip) { console.warn('DogAnimator: no clip', name); return this; }
    const m = this.meta[name] || {};
    const mask = opts.mask || (this.riding ? 'upper' : 'full');
    const fadeIn = opts.fade ?? Math.min(0.15, this.cfg.fade);
    const fadeOut = opts.fadeOut ?? this.cfg.fade;
    if (mask === 'upper') {
      if (this.overlay) this.overlay.action.stop();
      const upper = this._upperClip(clip);
      const a = this.overlayMixer.clipAction(upper);
      // The previous run can still be queued for cleanup when this clip is retriggered.
      if (this._pendingStop === a) {
        a.stop();
        this._pendingStop = null;
      }
      a.reset().setLoop(THREE.LoopOnce, 0);
      a.clampWhenFinished = true;
      a.play();
      this.overlay = { name, action: a, w: 0, fadeIn, fadeOut, hold: !!(opts.hold ?? m.hold), events: m.events || {}, fired: new Set() };
      return this;
    }
    if (this.trig) this._weight(this.trig.action, 0, fadeIn);
    const a = this.mixer.clipAction(clip);
    a.reset().setLoop(THREE.LoopOnce, 0);
    a.clampWhenFinished = true;
    a.timeScale = opts.timeScale || 1;
    a.play();
    this._weight(a, 1, fadeIn, true);
    this._baseWeights(0, fadeIn);
    this.trig = { name, action: a, fadeOut, hold: !!(opts.hold ?? m.hold), next: opts.next ?? m.next,
                  events: m.events || {}, fired: new Set(), onDone: opts.onDone };
    return this;
  }

  /** Stop a held/masked one-shot and return to the base state. */
  release(fade = this.cfg.fade) {
    if (this.trig) { this._weight(this.trig.action, 0, fade); this.trig = null; this._baseWeights(1, fade); }
    if (this.overlay) this.overlay.release = fade;
    return this;
  }

  setLean(v) { this.leanTarget = THREE.MathUtils.clamp(v, -1, 1); return this; }
  setBrace(w) { this.braceTarget = THREE.MathUtils.clamp(w, 0, 1); return this; }
  setTuck(w) { this.tuckTarget = THREE.MathUtils.clamp(w, 0, 1); return this; }
  setSpeed(v) { this.speed = Math.max(0, v); return this; }
  lookAt(target, weight = 1) {
    this.look.target = target ? (this.look.target || new THREE.Vector3()).copy(target) : null;
    this.look.want = target ? weight : 0;
    return this;
  }

  update(dt, opts = {}) {
    dt = Math.min(Math.max(dt, 0), 0.1);
    if (this._pendingStop) { this._pendingStop.stop(); this._pendingStop = null; }
    this._trackMotion(dt, opts);
    this._updateLoco(dt);
    this._updateTrigger(dt);
    this._updateAdditive(dt);
    this._updateWeights(dt);
    if (this._postRest) this._post.forEach((b, i) => b.quaternion.copy(this._postRest[i]));
    this.mixer.update(dt);
    if (this._postRest) this._post.forEach((b, i) => this._postRest[i].copy(b.quaternion));
    else this._postRest = this._post.map(b => b.quaternion.clone());
    this._applyOverlay(dt);
    this.model.updateMatrixWorld(true);
    this._applyLook(dt);
    this._applySprings(dt);
    return this;
  }

  // ------------------------------------------------------------------ internals
  _weight(action, target, fade, snapFromZero = false) {
    let e = this.weights.get(action);
    if (!e) { e = { w: 0, target: 0, rate: 0 }; this.weights.set(action, e); }
    if (snapFromZero && !action.isRunning() && e.w > 0 && e.target === 0) e.w = 0;
    e.target = target;
    e.rate = fade > 0 ? 1 / fade : Infinity;
    if (!isFinite(e.rate)) e.w = target;
    action.enabled = true;
    // a base clip faded to zero under a one-shot gets stopped; fading it back in must restart it
    if (target > 0 && !action.isScheduled()) action.play();
    action.setEffectiveWeight(e.w * (e.mul ?? 1));
  }

  _baseWeights(target, fade) {
    if (!this.base) return;
    if (this.base.name === 'Move') {
      for (const n of LOCO) if (this.clips[n]) this._weight(this.mixer.clipAction(this.clips[n]), target, fade);
      this.locoGroup = target;
    } else this._weight(this.base.action, target, fade);
  }

  _fadeBaseOut(fade) {
    if (!this.base) return;
    if (this.base.name === 'Move') {
      for (const n of LOCO) if (this.clips[n]) this._weight(this.mixer.clipAction(this.clips[n]), 0, fade);
    } else this._weight(this.base.action, 0, fade);
  }

  _updateWeights(dt) {
    for (const [a, e] of this.weights) {
      if (e.w < e.target) e.w = Math.min(e.target, e.w + e.rate * dt);
      else if (e.w > e.target) e.w = Math.max(e.target, e.w - e.rate * dt);
      a.setEffectiveWeight(e.w * (e.mul ?? 1));
      if (e.w === 0 && e.target === 0) { a.stop(); this.weights.delete(a); }
    }
  }

  _gaitSpeeds() {
    const s = this._scale();
    const g = {};
    for (const n of ['Walk', 'Trot', 'Run']) if (this.clips[n]) g[n] = (this.strideSpeed(n) || { Walk: 0.34, Trot: 1.6, Run: 4.2 }[n]) * s;
    return g;
  }

  _scale() { this.model.getWorldScale(_v); return _v.x; }

  _updateLoco(dt) {
    if (!this.base || this.base.name !== 'Move') return;
    const g = this._gaitSpeeds(), v = this.speed;
    const names = Object.keys(g);
    // piecewise-linear blend over gait centre speeds; Idle below a creep threshold
    const pts = [['Idle', 0], ['Walk', g.Walk * 0.25]];
    if (g.Walk) pts.push(['Walk', g.Walk * 1.15]);
    if (g.Trot) pts.push(['Trot', g.Trot * 0.8], ['Trot', g.Trot * 1.2]);
    if (g.Run) pts.push(['Run', g.Run * 0.75]);
    const w = { Idle: 0, Walk: 0, Trot: 0, Run: 0 };
    if (v <= pts[0][1]) w.Idle = 1;
    else if (v >= pts[pts.length - 1][1]) w[pts[pts.length - 1][0]] = 1;
    else for (let i = 0; i < pts.length - 1; i++) {
      const [na, va] = pts[i], [nb, vb] = pts[i + 1];
      if (v >= va && v <= vb) {
        const t = vb > va ? (v - va) / (vb - va) : 1;
        w[na] += 1 - t; w[nb] += t;
        break;
      }
    }
    // shared normalised phase: advance by the weighted cycle rate so feet stay planted
    let rate = 0, moving = 0;
    for (const n of names) {
      if (!w[n]) continue;
      const clip = this.clips[n];
      const dist = g[n] * clip.duration;            // world distance per cycle at timeScale 1
      rate += w[n] * Math.max(v, g[n] * 0.25) / dist;
      moving += w[n];
    }
    if (moving > 0) this.phase = (this.phase + dt * rate / moving) % 1;
    for (const n of LOCO) {
      const clip = this.clips[n];
      if (!clip) continue;
      const a = this.mixer.clipAction(clip);
      const e = this.weights.get(a);
      if (!e) continue;
      e.mul = w[n] ?? 0;
      if (n === 'Idle') { a.timeScale = 1; continue; }
      a.timeScale = 0;
      a.time = this.phase * clip.duration;
    }
  }

  _updateTrigger(dt) {
    const t = this.trig;
    if (t) {
      const a = t.action, dur = a.getClip().duration;
      for (const [ev, at] of Object.entries(t.events)) if (!t.fired.has(ev) && a.time >= at) { t.fired.add(ev); this.emit(ev, t.name); }
      if (!t.hold && a.time >= dur - t.fadeOut * 0.999 - dt) {
        this.trig = null;
        this._weight(a, 0, t.fadeOut);
        if (t.next && this.clips[t.next]) { this.base && this._fadeBaseOut(0); this.base = null; this.play(t.next, { fade: t.fadeOut }); }
        else this._baseWeights(1, t.fadeOut);
        this.emit('finished', t.name);
        t.onDone && t.onDone(t.name);
      }
    }
    const o = this.overlay;
    if (o) {
      const a = o.action, dur = a.getClip().duration;
      for (const [ev, at] of Object.entries(o.events)) if (!o.fired.has(ev) && a.time >= at) { o.fired.add(ev); this.emit(ev, o.name); }
      const ending = o.release !== undefined || (!o.hold && a.time >= dur - o.fadeOut - dt);
      if (ending) {
        const f = o.release ?? o.fadeOut;
        o.w = Math.max(0, o.w - dt / Math.max(f, 1e-3));
        if (o.w === 0) { this._pendingStop = a; this.overlay = null; this.emit('finished', o.name); }
      } else o.w = Math.min(1, o.w + dt / Math.max(o.fadeIn, 1e-3));
    }
  }

  _upperClip(clip) {
    this._upperCache ||= {};
    return this._upperCache[clip.name] ||= filterClip(clip, (b, prop) => UPPER.includes(b) && prop === 'quaternion', ':upper');
  }

  _applyOverlay(dt) {
    const o = this.overlay;
    if (!o) return;
    const bones = UPPER.map(n => this.bones[n]).filter(Boolean);
    const snap = bones.map(b => b.quaternion.clone());
    this.overlayMixer.update(dt);
    bones.forEach((b, i) => b.quaternion.slerpQuaternions(snap[i], _q.copy(b.quaternion), o.w));
  }

  _updateAdditive(dt) {
    const k = 1 - Math.exp(-dt / 0.06);
    this.lean += (this.leanTarget - this.lean) * k;
    this.brace += (this.braceTarget - this.brace) * k;
    this.tuck += (this.tuckTarget - this.tuck) * k;
    const full = this.riding;
    const set = (name, w) => {
      const e = this.additive[name];
      if (!e) return;
      e.full.setEffectiveWeight(full ? w : 0);
      e.body.setEffectiveWeight(full ? 0 : w);
    };
    set('LeanLeft', Math.max(0, -this.lean));
    set('LeanRight', Math.max(0, this.lean));
    set('Brace', this.brace);
    set('Tuck', this.tuck);
  }

  _trackMotion(dt, opts) {
    const m = this.motion;
    this.model.updateWorldMatrix(true, false);
    _v.setFromMatrixPosition(this.model.matrixWorld);
    if (!m.init || dt <= 0) { m.p.copy(_v); m.init = true; m.v.set(0, 0, 0); m.a.set(0, 0, 0); return; }
    const vel = opts.velocity ? _v2.copy(opts.velocity) : _v2.copy(_v).sub(m.p).divideScalar(dt);
    const acc = opts.accel ? _v3.copy(opts.accel) : _v3.copy(vel).sub(m.v).divideScalar(dt);
    const k = 1 - Math.exp(-dt / 0.05);
    m.a.lerp(acc, k);
    m.v.copy(vel);
    m.p.copy(_v);
  }

  _rotateBoneWorld(bone, qWorld) {
    bone.parent.getWorldQuaternion(_q2);
    _q3.copy(_q2).invert().multiply(qWorld).multiply(_q2);
    bone.quaternion.premultiply(_q3);
    bone.updateMatrixWorld(true);
  }

  _applyLook(dt) {
    const L = this.look, c = this.cfg.look;
    const head = this.bones.head, neck = this.bones.neck;
    if (!head || !neck) return;
    L.weight += (L.want - L.weight) * (1 - Math.exp(-dt / 0.2));
    if (L.weight < 1e-3 && !L.target) return;
    // desired look direction in model space (+X forward, +Y up, -Z left)
    this.model.getWorldQuaternion(_q);
    const inv = _q.clone().invert();
    head.getWorldPosition(_v);
    let yaw = 0, pitch = 0;
    if (L.target) {
      _v2.copy(L.target).sub(_v).applyQuaternion(inv);
      yaw = Math.atan2(-_v2.z, _v2.x);
      pitch = Math.atan2(_v2.y, Math.hypot(_v2.x, _v2.z));
    }
    // current snout direction (head bone +Y) in model space
    head.getWorldQuaternion(_q2);
    _v3.copy(Y).applyQuaternion(_q2).applyQuaternion(inv);
    const curYaw = Math.atan2(-_v3.z, _v3.x), curPitch = Math.atan2(_v3.y, Math.hypot(_v3.x, _v3.z));
    const behind = Math.abs(yaw) > 2.2 ? 0 : 1;
    const ty = L.target ? THREE.MathUtils.clamp(yaw, -c.maxYaw, c.maxYaw) - curYaw : 0;
    const rp = this._restPitch ?? 0;
    const tp = L.target ? THREE.MathUtils.clamp(pitch - rp, -c.maxPitch, c.maxPitch) + rp - curPitch : 0;
    const s = L.yaw;
    springStep(s, _v.set(ty * behind, tp * behind, 0), c.stiffness, 1, dt);
    const w = L.weight;
    if (Math.abs(s.x.x * w) + Math.abs(s.x.y * w) < 1e-4) return;
    const upW = _v2.set(0, 1, 0).applyQuaternion(_q);
    for (const [bone, share] of [[neck, c.neckShare], [head, 1 - c.neckShare]]) {
      bone.getWorldQuaternion(_q2);
      const fwd = _v3.copy(Y).applyQuaternion(_q2);
      const lat = fwd.clone().cross(upW).normalize();
      const q = new THREE.Quaternion().setFromAxisAngle(upW, s.x.x * w * share)
        .multiply(new THREE.Quaternion().setFromAxisAngle(lat, s.x.y * w * share));
      this._rotateBoneWorld(bone, q);
    }
  }

  _applySprings(dt) {
    if (!this.springs.length || dt <= 0) return;
    const scale = this._scale() || 1;
    this.model.getWorldQuaternion(_q);
    const inv = _q.clone().invert();
    // inertial drive in model space, in body-lengths: ears swing against acceleration and stream with speed
    const aL = this.motion.a.clone().applyQuaternion(inv).divideScalar(scale);
    const vL = this.motion.v.clone().applyQuaternion(inv).divideScalar(scale);
    for (const s of this.springs) {
      const p = s.p;
      const drive = _v.copy(aL).multiplyScalar(-p.accel).addScaledVector(vL, -p.drag);
      drive.y -= Math.min(0, aL.y) * p.accel * p.lift;          // free fall lifts floppy ears
      drive.multiplyScalar(s.scale).clampLength(0, p.max);
      springStep(s, drive, p.stiffness * s.kscale, p.damping, dt);
      if (s.x.lengthSq() < 1e-8) continue;
      // tilt the bone so its tip moves along the (model-space) deflection
      const bone = s.bone;
      bone.getWorldQuaternion(_q2);
      const dirW = _v2.copy(Y).applyQuaternion(_q2);
      const dW = _v3.copy(s.x).applyQuaternion(_q);
      dW.addScaledVector(dirW, -dW.dot(dirW));
      const ang = Math.min(dW.length(), p.max);
      if (ang < 1e-5) continue;
      const axis = dirW.clone().cross(dW).normalize();
      this._rotateBoneWorld(bone, new THREE.Quaternion().setFromAxisAngle(axis, ang));
    }
  }
}

export default DogAnimator;
