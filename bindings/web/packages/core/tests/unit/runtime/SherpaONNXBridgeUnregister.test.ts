import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('@runanywhere/web/backend', async () => {
  const errors = await import('../../../src/Foundation/RACErrors.js');
  return {
    RAC_ERROR_MODULE_ALREADY_REGISTERED: errors.RAC_ERROR_MODULE_ALREADY_REGISTERED,
    RAC_ERROR_MODULE_NOT_FOUND: errors.RAC_ERROR_MODULE_NOT_FOUND,
    RAC_ERROR_PLUGIN_BUSY: errors.RAC_ERROR_PLUGIN_BUSY,
    PlatformAdapter: class {},
    BackendWorkerHost: class {},
    SDKException: Error,
    SDKLogger: class {
      info = vi.fn();
      warning = vi.fn();
      error = vi.fn();
      debug = vi.fn();
    },
    completeNativePhase1ForModule: vi.fn(),
    missingSpeechBackendExports: vi.fn(() => []),
    registerRAGProvider: vi.fn(),
    registerVoiceAgentProvider: vi.fn(),
    registerWasmModule: vi.fn(),
    speechBackendRequirementMessage: vi.fn(() => ''),
    unregisterWasmModule: vi.fn(),
    redactResourceURL: (u: string) => u,
    clearOnnxBackendWorkerDead: vi.fn(),
    getBackendWorkerFactory: vi.fn(() => null),
    setBackendWorkerFactory: vi.fn(),
    setOnnxBackendWorkerRequired: vi.fn(),
    setRuntimeDegradedReason: vi.fn(),
    setSpeechAccelerationMode: vi.fn(),
  };
});

vi.mock('@runanywhere/proto-ts/defaults/pool', () => ({
  workerDefaults: {
    workerInitTimeoutMs: 30_000,
    workerInferTimeoutMs: 30_000,
  },
}));

import { RAC_ERROR_PLUGIN_BUSY } from '../../../src/Foundation/RACErrors.js';
import { SherpaONNXBridge } from '../../../../onnx/src/Foundation/SherpaONNXBridge.js';
import { ONNX } from '../../../../onnx/src/ONNX.js';

interface FakeOnnxModule {
  _rac_backend_onnx_register: ReturnType<typeof vi.fn>;
  _rac_backend_sherpa_register: ReturnType<typeof vi.fn>;
  _rac_backend_onnx_unregister?: ReturnType<typeof vi.fn>;
  _rac_backend_sherpa_unregister?: ReturnType<typeof vi.fn>;
  _rac_shutdown: ReturnType<typeof vi.fn>;
}

function makeFakeModule(overrides: Partial<FakeOnnxModule> = {}): FakeOnnxModule {
  return {
    _rac_backend_onnx_register: vi.fn(() => 0),
    _rac_backend_sherpa_register: vi.fn(() => 0),
    _rac_backend_onnx_unregister: vi.fn(() => 0),
    _rac_backend_sherpa_unregister: vi.fn(() => 0),
    _rac_shutdown: vi.fn(() => 0),
    ...overrides,
  };
}

function installLoadedModule(bridge: SherpaONNXBridge, module: FakeOnnxModule): void {
  const internal = bridge as unknown as {
    _module: unknown;
    _loaded: boolean;
    _onnxBackendRegistered: boolean;
    _sherpaBackendRegistered: boolean;
    _bridgeOwnedInit: boolean;
    _platformAdapter: { cleanup: () => void } | null;
  };
  internal._module = module;
  internal._loaded = true;
  internal._onnxBackendRegistered = true;
  internal._sherpaBackendRegistered = true;
  internal._bridgeOwnedInit = true;
  internal._platformAdapter = { cleanup: vi.fn() };
}

describe('SherpaONNXBridge unregister recovery (#1628)', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    const internal = SherpaONNXBridge.shared as unknown as {
      _module: unknown;
      _loaded: boolean;
      _loading: unknown;
      _onnxBackendRegistered: boolean;
      _sherpaBackendRegistered: boolean;
      _bridgeOwnedInit: boolean;
      _platformAdapter: unknown;
    };
    internal._module = null;
    internal._loaded = false;
    internal._loading = null;
    internal._onnxBackendRegistered = false;
    internal._sherpaBackendRegistered = false;
    internal._bridgeOwnedInit = false;
    internal._platformAdapter = null;
  });

  it('keeps the module and flags intact on RAC_ERROR_PLUGIN_BUSY so a retry can finish', () => {
    const bridge = SherpaONNXBridge.shared;
    const mod = makeFakeModule({
      _rac_backend_onnx_unregister: vi.fn(() => RAC_ERROR_PLUGIN_BUSY),
      _rac_backend_sherpa_unregister: vi.fn(() => 0),
    });
    installLoadedModule(bridge, mod);

    ONNX.unregister();

    expect(ONNX.registrationState).toBe('registered');
    expect(bridge.isLoaded).toBe(true);
    expect(bridge.isBackendRegistered).toBe(true);
    expect(mod._rac_shutdown).not.toHaveBeenCalled();

    // Unloading the leased model allows the retry to complete teardown.
    mod._rac_backend_onnx_unregister!.mockReturnValue(0);
    ONNX.unregister();

    expect(ONNX.registrationState).toBe('unregistered');
    expect(bridge.isLoaded).toBe(false);
    expect(bridge.isBackendRegistered).toBe(false);
    expect(mod._rac_shutdown).toHaveBeenCalledTimes(1);
  });

  it('completes teardown when native unregister throws and lets register() load a fresh module', async () => {
    const bridge = SherpaONNXBridge.shared;
    const trapped = makeFakeModule({
      _rac_backend_onnx_unregister: vi.fn(() => {
        throw new Error('RuntimeError: unreachable');
      }),
    });
    installLoadedModule(bridge, trapped);

    ONNX.unregister();

    expect(ONNX.registrationState).toBe('unregistered');
    expect(bridge.isLoaded).toBe(false);
    expect(bridge.isBackendRegistered).toBe(false);

    const fresh = makeFakeModule();
    const doLoadSpy = vi
      .spyOn(bridge as unknown as { _doLoad: () => Promise<void> }, '_doLoad')
      .mockImplementation(async () => {
        installLoadedModule(bridge, fresh);
      });

    await ONNX.register({ preferBackendWorker: false });

    expect(doLoadSpy).toHaveBeenCalledTimes(1);
    expect(ONNX.registrationState).toBe('registered');
    expect(bridge.isLoaded).toBe(true);
  });

  it('completes teardown when the unregister export is missing and lets register() load a fresh module', async () => {
    const bridge = SherpaONNXBridge.shared;
    const customWasm = makeFakeModule({
      _rac_backend_sherpa_unregister: undefined,
    });
    installLoadedModule(bridge, customWasm);

    ONNX.unregister();

    expect(ONNX.registrationState).toBe('unregistered');
    expect(bridge.isLoaded).toBe(false);
    expect(bridge.isBackendRegistered).toBe(false);

    const fresh = makeFakeModule();
    const doLoadSpy = vi
      .spyOn(bridge as unknown as { _doLoad: () => Promise<void> }, '_doLoad')
      .mockImplementation(async () => {
        installLoadedModule(bridge, fresh);
      });

    await ONNX.register({ preferBackendWorker: false });

    expect(doLoadSpy).toHaveBeenCalledTimes(1);
    expect(ONNX.registrationState).toBe('registered');
    expect(bridge.isLoaded).toBe(true);
  });

  it('completes teardown on an unexpected non-busy unregister return code', () => {
    const bridge = SherpaONNXBridge.shared;
    const mod = makeFakeModule({
      _rac_backend_onnx_unregister: vi.fn(() => -999),
    });
    installLoadedModule(bridge, mod);

    ONNX.unregister();

    expect(ONNX.registrationState).toBe('unregistered');
    expect(bridge.isLoaded).toBe(false);
    expect(bridge.isBackendRegistered).toBe(false);
  });
});
