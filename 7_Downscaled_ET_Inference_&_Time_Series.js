// ============================================================================
// USER CONFIGURATION — Edit these before running
// ============================================================================
// GEE Asset: Trained RF model for the target AEZ (exported by Script 5 / Colab)
// Asset name follows the pattern: rf_aez{num}_final
var RF_ASSET = "projects/shuvamdownscalinget/assets/rf_aez4_final"; // ← UPDATE to your AEZ model asset

// Point of interest — use Script 6 to find coordinates and AEZ label for your site
var lonLat = [77.94713, 27.24311]; // ← UPDATE: [longitude, latitude] of your inference location

// Spatial inference date range — picks the best Landsat scene within this window
var dateRange = ['2022-03-01', '2022-03-31']; // ← UPDATE: [start_date, end_date]

// Annual time-series year — generates month-by-month ET chart for this year
var year = 2022; // ← UPDATE to your target year

// Image Collections — update only if switching to a different sensor/product version
var LANDSAT_COL = "LANDSAT/LC08/C02/T1_L2";       // Landsat 8 Collection 2 Tier 1
var MODIS_COL   = "MODIS/006/MOD16A2";             // MODIS ET 500m 8-day
var GLDAS_COL   = "NASA/GLDAS/V021/NOAH/G025/T3H"; // GLDAS climate drivers

// Visualization palette
var palette = ['#8B4513', '#F5F5DC', '#C1D7AE', '#228B22', '#004400']; // ← UPDATE if desired
var NODATA = -9999;
// ============================================================================

// 1. ASSETS SETUP
var assetPath = RF_ASSET;
var region    = ee.Geometry.Point(lonLat).buffer(1000).bounds();

var featureBands = [
    'MSAVI', 'NDMI', 'NDVI', 'NDWI', 'SAVI', 'NDBI', 'NDIIB7', 'Albedo', 'LST',
    'Rainf_tavg', 'RootMoist_inst', 'SoilMoi0_10cm_inst', 'CanopInt_inst',
    'AvgSurfT_inst', 'Qair_f_inst', 'Wind_f_inst', 'Psurf_f_inst',
    'SoilTMP0_10cm_inst', 'Qsb_acc', 'Swnet_tavg', 'Lwnet_tavg',
    'Qg_tavg', 'Qh_tavg', 'Qle_tavg', 'SWdown_f_tavg', 'Tair_f_inst'
];

// 2. CORE FUNCTIONS
var calculateLandsatIndices = function(img) {
  var ndvi   = img.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI');
  var savi   = img.expression('((NIR-R)/(NIR+R+0.5))*1.5', {
    'NIR': img.select('SR_B5'), 'R': img.select('SR_B4')
  }).rename('SAVI');
  var msavi  = img.expression('(2*NIR+1-sqrt(pow((2*NIR+1),2)-8*(NIR-R)))/2', {
    'NIR': img.select('SR_B5'), 'R': img.select('SR_B4')
  }).rename('MSAVI');
  var ndbi   = img.normalizedDifference(['SR_B6', 'SR_B5']).rename('NDBI');
  var ndwi   = img.normalizedDifference(['SR_B3', 'SR_B5']).rename('NDWI');
  var ndmi   = img.normalizedDifference(['SR_B5', 'SR_B6']).rename('NDMI');
  var ndii   = img.normalizedDifference(['SR_B5', 'SR_B7']).rename('NDIIB7');
  var albedo = img.expression('((0.356*B1)+(0.130*B2)+(0.373*B3)+(0.085*B4)+(0.072*B5)-0.018)/1.016', {
      'B1': img.select('SR_B1'), 'B2': img.select('SR_B2'), 'B3': img.select('SR_B3'),
      'B4': img.select('SR_B4'), 'B5': img.select('SR_B5')
  }).rename('Albedo');
  var lst    = img.select('ST_B10').multiply(0.00341802).add(149.0).rename('LST');
  return img.addBands([ndvi, savi, msavi, ndbi, ndwi, ndmi, ndii, albedo, lst]);
};

var getClassifier = function() {
  return ee.Classifier.decisionTreeEnsemble(
    ee.FeatureCollection(assetPath).aggregate_array('tree')
      .map(function(s){ return ee.String(s).replace('#.*', '', 'g').trim(); })
  );
};

var predictDailyET = function(ls_img) {
  var ls_indices = calculateLandsatIndices(ls_img);
  var clim = ee.ImageCollection(GLDAS_COL)
    .filterBounds(region)
    .filterDate(ls_img.date().advance(-12, 'hour'), ls_img.date().advance(12, 'hour'))
    .mean().resample('bilinear').reproject({crs: ls_img.select('SR_B5').projection(), scale: 30});
  return ls_indices.addBands(clim).select(featureBands).classify(getClassifier()).rename('ET_daily');
};

// 3. PROCESSING: SPATIAL & TEMPORAL
var landsatCol = ee.ImageCollection(LANDSAT_COL).filterBounds(region);
var modisCol   = ee.ImageCollection(MODIS_COL).filterBounds(region);

// Spatial Inference using the defined dateRange
var inferenceL8  = landsatCol.filterDate(dateRange[0], dateRange[1]).sort('CLOUD_COVER').first();
var predictedET  = predictDailyET(inferenceL8).clip(region);
var modisET      = modisCol
  .filterDate(ee.Date(dateRange[0]).advance(-8, 'day'), ee.Date(dateRange[1]).advance(1, 'day'))
  .sort('system:time_start', false)
  .first().select('ET').divide(8).unmask(NODATA).clip(region);

// Annual Time Series with Neighbor-Based Interpolation
var months     = ee.List.sequence(1, 12);
var rawMonthly = ee.ImageCollection.fromImages(months.map(function(m) {
  var start  = ee.Date.fromYMD(year, m, 1);
  var m_modis = modisCol.filterDate(start, start.advance(1, 'month')).select('ET').mean().divide(8).rename('MODIS_ET');
  var m_pred  = landsatCol.filterDate(start, start.advance(1, 'month')).map(predictDailyET).mean().rename('Predicted_ET');
  return m_pred.addBands(m_modis).set('month', m).set('system:time_start', start.millis());
}));

var interpolatedMonthly = rawMonthly.map(function(img) {
  var time      = img.get('system:time_start');
  var neighbors = rawMonthly.select('Predicted_ET').filterDate(ee.Date(time).advance(-30, 'day'), ee.Date(time).advance(30, 'day'));
  var etInterp  = img.select('Predicted_ET').unmask(neighbors.mean()).unmask(NODATA);
  return etInterp.addBands(img.select('MODIS_ET')).set('month', img.get('month')).set('system:time_start', time);
});

// 4. CHARTING & DYNAMIC VISUALIZATION
var monthlyStats = interpolatedMonthly.map(function(img) {
  var statsImg = img.updateMask(img.neq(NODATA));
  var res = statsImg.reduceRegion({reducer: ee.Reducer.mean(), geometry: region, scale: 30});
  return ee.Feature(null, res).set('month', img.get('month'));
});

print(ui.Chart.feature.byFeature(monthlyStats, 'month', ['Predicted_ET', 'MODIS_ET']).setOptions({
  title: 'Monthly Interpolated ET (' + year + ')',
  series: {
    0: {color: 'blue', labelInLegend: 'Predicted ET (30m)'},
    1: {color: 'red',  labelInLegend: 'MODIS ET (500m)'}
  }
}));

// DYNAMIC SCALING CALCULATION
var modisETMasked = modisET.updateMask(modisET.neq(NODATA));
var visStats = predictedET.addBands(modisETMasked.rename('MODIS_ET')).reduceRegion({
  reducer: ee.Reducer.min().combine(ee.Reducer.max(), '', true),
  geometry: region,
  scale: 30,
  maxPixels: 1e9
});

visStats.evaluate(function(s) {
  var minVal = Math.min(s.ET_daily_min, s.MODIS_ET_min);
  var maxVal = Math.max(s.ET_daily_max, s.MODIS_ET_max);
  
  var vis = {min: minVal, max: maxVal, palette: palette};
  
  Map.centerObject(region, 14);
  Map.addLayer(inferenceL8.clip(region), {bands: ['SR_B4', 'SR_B3', 'SR_B2'], min: 7000, max: 15000}, '1. Landsat RGB (Selected Range)');
  Map.addLayer(modisETMasked, vis, '2. MODIS ET 500m (Dynamic)');
  Map.addLayer(predictedET, vis, '3. Downscaled ET 30m (Dynamic)');
  
  print('Inference Complete. Absolute Range (0.1mm):', minVal.toFixed(2), 'to', maxVal.toFixed(2));
});