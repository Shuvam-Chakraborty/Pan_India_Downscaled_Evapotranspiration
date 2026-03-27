// ============================================================================
// USER CONFIGURATION — Edit these before running
// ============================================================================
// Input: Your Agro-Ecological Zones FeatureCollection asset
var AEZ_ASSET    = "users/mtpictd/agro_eco_regions"; // ← UPDATE to your GEE asset path

// Output: GEE asset path where the masked training tiles will be saved
// This asset is used as input in Script 3
var OUTPUT_ASSET = "projects/shuvamdownscalinget/assets/pan_india_aez_training_tiles_masked"; // ← UPDATE to your GEE project path
// ============================================================================

// 1. ASSETS AND CONFIGURATION
var agro_eco_zones = ee.FeatureCollection(AEZ_ASSET);

var aez_points_map = {
  'AEZ_1':  [[74.479, 36.295],[76.225, 35.565],[77.401, 34.522],[78.936, 35.237],[78.28, 33.502]], 
  'AEZ_2':  [[74.657, 30.008],[75.36, 28.687],[73.207, 27.894],[72.741, 26.039],[70.896, 26.885],[71.906, 24.289],[69.441, 23.528]], 
  'AEZ_3':  [[75.623, 16.427],[76.404, 15.201],[77.514, 14.306]],
  'AEZ_4':  [[72.957, 23.568],[75.11, 26.199],[75.77, 30.566],[77.22, 29.002],[77.352, 27.415],[79.153, 27.609],[79.609, 25.910],[77.923, 25.982],[81.274, 25.729],[78.9959, 26.7634]], 
  'AEZ_5':  [[71.016, 21.547],[73.455, 21.925],[74.461, 22.808],[75.879, 24.977],[75.9894, 21.919]],   
  'AEZ_6':  [[75.154, 15.394],[74.517, 17.229],[74.605, 20.328],[76.143, 20.278],[76.627, 17.031],[75.55, 18.629],[76.934, 19.025],[77.857, 20.184],[78.325, 19.361]],
  'AEZ_7':  [[78.88, 14.572],[78.759, 16.087],[81.088, 17.108],[80.286, 17.842],[79.308, 18.197],[78.31, 17.334],[77.629, 15.744],[79.725, 16.83]],   
  'AEZ_8':  [[77.875, 10.227],[78.776, 11.069],[77.619, 12.178],[76.534, 13.331],[79.127, 13.139],[78.919, 11.955]],  
  'AEZ_9':  [[76.071, 31.142],[77.763, 29.741],[80.795, 27.445],[82.916, 26.18],[83.817, 25.507],[85.003, 25.011]],
  'AEZ_10': [[77.487, 24.402],[76.916, 23.327],[78.509, 22.508],[79.366, 21.223],[80.41, 22.213],[79.711, 24.559],[81.673, 23.791],[78.92, 23.676],[80.205, 23.273]], 
  'AEZ_11': [[81.607, 21.066],[82.179, 22.331],[83.145, 23.495],[84.1, 23.78],[84.419, 22.963],[85.123, 23.988],[83.163, 22.497]], 
  'AEZ_12': [[80.769, 19.585],[81.978, 18.15],[82.285, 19.215],[84.351, 20.372],[86.35, 21.889],[84.702, 21.848],[86.405, 23.46]],
  'AEZ_13': [[82.118, 27.345],[83.667, 26.807],[85.058, 26.186],[86.169, 26.019],[86.497, 24.957],[87.277, 25.89]], 
  'AEZ_14': [[74.585, 34.326],[75.917, 32.994],[77.132, 31.713],[78.187, 30.774],[79.549, 29.558]], 
  'AEZ_15': [[92.614, 24.737],[95.21, 27.461],[94.09, 26.846],[90.914, 26.315],[88.225, 25.336],[88.104, 24.028],[87.577, 23.102],[88.44, 22.49]],
  'AEZ_16': [[88.422, 27.494],[90.345, 26.652],[92.74, 27.377],[93.882, 28.067],[96.519, 28.009],[95.53, 28.628]],   
  'AEZ_17': [[90.636, 25.512],[92.723, 25.492],[93.806, 25.25],[94.657, 26.214],[93.806, 24.619],[92.84, 23.496],[91.774, 23.818]], 
  'AEZ_18': [[79.694, 10.81],[80.827, 16.224],[78.727, 9.382],[80.134, 12.96],[83.034, 17.914],[86.374, 20.281],[84.6553, 19.3023]],
  'AEZ_19': [[73.195, 20.71],[73.173, 19.14],[73.552, 16.878],[75.202, 13.164],[74.556, 14.656],[76.105, 11.414],[76.489, 10.238],[76.819, 9.22]]
};

// 2. SERVER-SIDE FEATURE COLLECTION GENERATION
// Convert the dictionary to a list of server-side features
var features = Object.keys(aez_points_map).map(function(aez_key) {
  return aez_points_map[aez_key].map(function(coords, index) {
    return ee.Feature(ee.Geometry.Point(coords), {
      'aez_group': aez_key,
      'tile_num': index + 1
    });
  });
});

var pointsFC = ee.FeatureCollection(ee.List(features).flatten());

var maskedTiles = pointsFC.map(function(feature) {
  var p = feature.geometry();
  var fullTile = p.buffer(40000).bounds();
  
  // Find which agro-eco region contains this point center
  var parentAEZ = agro_eco_zones.filterBounds(p).first();
  
  // Intersect with boundary if found, otherwise keep full tile for safety
  var clippedGeom = ee.Algorithms.If(
    parentAEZ,
    fullTile.intersection(parentAEZ.geometry(), ee.ErrorMargin(1)),
    fullTile
  );
  
  // Return feature with masked geometry and parent attributes 
  return feature.setGeometry(clippedGeom)
    .set('ae_regcode', ee.Feature(parentAEZ).get('ae_regcode'))
    .set('region', ee.Feature(parentAEZ).get('physio_reg'));
});

// 3. ASSET EXPORT
// This triggers an export task in the "Tasks" tab
// OUTPUT: GEE Asset at OUTPUT_ASSET path defined in USER CONFIGURATION above
Export.table.toAsset({
  collection: maskedTiles,
  description: 'Pan_India_Masked_Training_Tiles',
  assetId: OUTPUT_ASSET
});

// 4. MAP VISUALIZATION (For Verification)
Map.centerObject(agro_eco_zones, 4);
Map.addLayer(agro_eco_zones.style({color: '444444', width: 1, fillColor: '00000000'}), {}, 'AEZ Boundaries');
Map.addLayer(maskedTiles, {color: 'FF0000'}, 'Masked Training Tiles (Preview)');

print('PAN-INDIA EXPORT SCRIPT READY');
print('1. Go to the "Tasks" tab on the right.');
print('2. Find "Pan_India_Masked_Training_Tiles" and click RUN.');
print('3. Once finished, use this asset in Script 3 (Training Tiles Export).');