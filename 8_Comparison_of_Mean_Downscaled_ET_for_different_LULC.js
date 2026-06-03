// ============================================================================
// USER CONFIGURATION — Edit these before running
// ============================================================================
// GEE Asset: Trained RF model for the target AEZ (exported by Script 5 / Colab)
// Asset name follows the pattern: rf_aez{num}_final
var RF_ASSET = "projects/shuvamdownscalinget/assets/rf_aez4_final"; // ← UPDATE to your AEZ model asset

// Target year for the annual LULC time-series analysis
var YEAR = 2022; // ← UPDATE to your target year

// LULC study sites — use Script 6 to find coordinates for your locations
// Each entry needs a name and a [longitude, latitude] point within the AEZ
var lulcPoints = [                                                    // ← UPDATE to your site coordinates
  {name: 'Forest',   point: ee.Geometry.Point([77.85984, 27.24284])},
  {name: 'Crop',     point: ee.Geometry.Point([77.82846, 27.22998])},
  {name: 'Built-up', point: ee.Geometry.Point([77.87481, 27.23605])},
  {name: 'Shrub',    point: ee.Geometry.Point([77.89692, 27.23157])}
];

// Image Collections — update only if switching to a different sensor/product version
var LANDSAT_COL = "LANDSAT/LC08/C02/T1_L2";        // Landsat 8 Collection 2 Tier 1
var GLDAS_COL   = "NASA/GLDAS/V021/NOAH/G025/T3H";  // GLDAS climate drivers
var NODATA = -9999;
// ============================================================================

// 1. SETUP & GEOMETRY
var assetPath = RF_ASSET;
var year      = YEAR;

// 100m buffer for focused LULC analysis
var allRegions = ee.FeatureCollection(lulcPoints.map(function(obj) {
  return ee.Feature(obj.point.buffer(100).bounds(), {LULC: obj.name});
}));

var featureBands = [
    'MSAVI', 'NDMI', 'NDVI', 'NDWI', 'SAVI', 'NDBI', 'NDIIB7', 'Albedo', 'LST',
    'Rainf_tavg', 'RootMoist_inst', 'SoilMoi0_10cm_inst', 'CanopInt_inst',
    'AvgSurfT_inst', 'Qair_f_inst', 'Wind_f_inst', 'Psurf_f_inst',
    'SoilTMP0_10cm_inst', 'Qsb_acc', 'Swnet_tavg', 'Lwnet_tavg',
    'Qg_tavg', 'Qh_tavg', 'Qle_tavg', 'SWdown_f_tavg', 'Tair_f_inst'
];

// 2. CORE FUNCTIONS
function get30mFeatures(img) {
  var ndvi   = img.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI');
  var savi   = img.expression('((NIR-R)/(NIR+R+0.5))*1.5', {NIR: img.select('SR_B5'), R: img.select('SR_B4')}).rename('SAVI');
  var msavi  = img.expression('(2*NIR+1-sqrt(pow((2*NIR+1),2)-8*(NIR-R)))/2', {NIR: img.select('SR_B5'), R: img.select('SR_B4')}).rename('MSAVI');
  var ndbi   = img.normalizedDifference(['SR_B6', 'SR_B5']).rename('NDBI');
  var ndwi   = img.normalizedDifference(['SR_B3', 'SR_B5']).rename('NDWI');
  var ndmi   = img.normalizedDifference(['SR_B5', 'SR_B6']).rename('NDMI');
  var ndii   = img.normalizedDifference(['SR_B5', 'SR_B7']).rename('NDIIB7');
  var albedo = img.expression('((0.356*B1)+(0.13*B2)+(0.373*B3)+(0.085*B4)+(0.072*B5)-0.018)/1.016', {B1: img.select('SR_B1'), B2: img.select('SR_B2'), B3: img.select('SR_B3'), B4: img.select('SR_B4'), B5: img.select('SR_B5')}).rename('Albedo');
  var lst    = img.select('ST_B10').multiply(0.00341802).add(149.0).rename('LST');
  return img.addBands([ndvi, savi, msavi, ndbi, ndwi, ndmi, ndii, albedo, lst]);
}

var predictDailyET = function(img) {
  var ls_indices = get30mFeatures(img);
  var clim = ee.ImageCollection(GLDAS_COL)
    .filterBounds(allRegions).filterDate(img.date().advance(-12, 'hour'), img.date().advance(12, 'hour'))
    .mean().resample('bilinear').reproject({crs: img.select('SR_B5').projection(), scale: 30});
  var classifier = ee.Classifier.decisionTreeEnsemble(
    ee.FeatureCollection(assetPath).aggregate_array('tree')
      .map(function(s){ return ee.String(s).replace('#.*', '', 'g').trim(); }));
  return ls_indices.addBands(clim).select(featureBands).classify(classifier).rename('ET');
};

// 3. TEMPORAL PIPELINE WITH GAP FILLING
var rawMonthly = ee.ImageCollection.fromImages(ee.List.sequence(1, 12).map(function(m) {
  var start = ee.Date.fromYMD(year, m, 1);
  var l8Col = ee.ImageCollection(LANDSAT_COL).filterBounds(allRegions).filterDate(start, start.advance(1, 'month')).sort('CLOUD_COVER');
  var etRate = l8Col.map(predictDailyET).mean().rename('ET');
  return etRate.set('month', m).set('system:time_start', start.millis());
}));

var interpolatedMonthly = rawMonthly.map(function(img) {
  var time      = img.get('system:time_start');
  var neighbors = rawMonthly.select('ET').filterDate(ee.Date(time).advance(-30, 'day'), ee.Date(time).advance(30, 'day'));
  return img.select('ET').unmask(neighbors.mean()).unmask(NODATA)  // Interpolation
    .set('month', img.get('month')).set('system:time_start', time);
});

// 4. CHARTING & DYNAMIC VISUALIZATION
var chartData = interpolatedMonthly.map(function(img) {
  return allRegions.map(function(feature) {
    var statsImg = img.updateMask(img.neq(NODATA));
    var meanVal = statsImg.reduceRegion({reducer: ee.Reducer.mean(), geometry: feature.geometry(), scale: 30}).get('ET');
    return ee.Feature(null, {'ET': meanVal, 'Month': img.get('month'), 'LULC': feature.get('LULC')});
  });
}).flatten();

print(ui.Chart.feature.groups(chartData.sort('Month'), 'Month', 'ET', 'LULC')
  .setChartType('LineChart').setOptions({
    title: 'Interpolated mean ET for LULC Regions (AEZ_4, ' + year + ')',
    vAxis: {title: 'ET (0.1 mm/day)'},
    series: {
      0: {color: '#00FF00'},
      1: {color: '#0000FF'},
      2: {color: '#FFFF00'},
      3: {color: '#FF0000'}
    }
  }));

// --- DYNAMIC VISUALIZATION (OCTOBER) ---
var octImg       = ee.ImageCollection(LANDSAT_COL).filterBounds(allRegions).filterDate(year + '-10-01', year + '-11-01').sort('CLOUD_COVER').first();
var finalPredicted = predictDailyET(octImg).clip(allRegions.geometry());
var dynamicScale = finalPredicted.reduceRegion({reducer: ee.Reducer.percentile([2, 98]), geometry: allRegions.geometry(), scale: 30});

dynamicScale.evaluate(function(res) {
  var visPalette = ['#d7191c', '#fdae61', '#ffffbf', '#a6d96a', '#1a9641'];
  Map.centerObject(allRegions, 14);
  Map.addLayer(finalPredicted, {min: res.ET_p2, max: res.ET_p98, palette: visPalette}, 'Downscaled ET (30m Dynamic October)');
  
  allRegions.evaluate(function(fc) {
    fc.features.forEach(function(f) {
      var colors = {'Forest': '#00FF00', 'Crop': '#0000FF', 'Built-up': '#FFFF00', 'Shrub': '#FF0000'};
      Map.addLayer(ee.Geometry(f.geometry), {color: colors[f.properties.LULC]}, f.properties.LULC + ' Area', false);
    });
  });
});