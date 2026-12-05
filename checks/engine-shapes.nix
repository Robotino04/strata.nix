{
  stdenv,
  strataEngine,
  strataEngineQ4,
}:

# The expert kernels take their widths from the shape a binary was compiled for, so the pairing
# of family and shape is part of the packaging: qwen4's pack fails a flash_next engine at the
# first request ("native experts: expert geometry is not whole blocks"). Both answers are read
# from the binaries themselves (`strata --geometry`, engine/cmake/strata_geometry.cmake).
stdenv.mkDerivation {
  name = "strata-engine-shapes";

  nativeBuildInputs = [ strataEngine strataEngineQ4 ];

  buildCommand = ''
    main_shape=$(${strataEngine}/bin/strata --geometry)
    q4_shape=$(${strataEngineQ4}/bin/strata --geometry)
    [[ "$main_shape" == "flash_next" ]] || {
      echo "the main engine reports $main_shape, expected flash_next"; exit 1; }
    [[ "$q4_shape" == "q4_lite" ]] || {
      echo "the qwen4 engine reports $q4_shape, expected q4_lite"; exit 1; }
    grep -q '"geometry": "flash_next"' ${strataEngine}/bin/BUILD.json || {
      echo "the main engine's BUILD.json does not name its shape"; exit 1; }
    grep -q '"geometry": "q4_lite"' ${strataEngineQ4}/bin/BUILD.json || {
      echo "the qwen4 engine's BUILD.json does not name its shape"; exit 1; }
    if [[ -e ${strataEngineQ4}/bin/strata-device || -e ${strataEngineQ4}/bin/strata-hy4 ]]; then
      echo "the q4 shape build installed family binaries; it must carry the main program only"
      exit 1
    fi
    touch $out
  '';
}
